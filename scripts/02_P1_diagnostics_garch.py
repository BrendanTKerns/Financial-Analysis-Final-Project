"""BUS 493 Part 1: Risk and volatility.

Run this file in your Python editor or from the repository root:
    python scripts/02_P1_diagnostics_garch.py

Install the required packages once:
    python -m pip install yfinance pandas numpy scipy matplotlib statsmodels arch

A run fetches adjusted daily prices, prints the results, and saves the tables
and figures beside the script for Part1_Walkthrough.ipynb.
"""
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import time
import warnings

import matplotlib
matplotlib.use("Agg")  # Save the figures on desktop and headless Python installations.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from arch import arch_model
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, adfuller, kpss

try:
    from fda_utils import get_prices, TRADING_DAYS
    PRICE_SOURCE = "Yahoo Finance adjusted Close via fda_utils.get_prices"
except ModuleNotFoundError as error:
    if error.name != "fda_utils":
        raise

    # A downloaded copy of this script can run outside the course repository.
    TRADING_DAYS = 252
    PRICE_SOURCE = "Yahoo Finance adjusted Close via yfinance"

    def get_prices(tickers, start, end, price="Close", use_cache=False):
        raw = yf.download(
            tickers, start=start, end=end, auto_adjust=True, group_by="column",
            progress=False, threads=False, keepna=True, timeout=30,
        )
        if raw is None or raw.empty:
            raise ValueError("Yahoo returned no prices. Check your connection.")
        closes = raw[price]
        if isinstance(closes, pd.Series) and len(tickers) == 1:
            closes = closes.to_frame(tickers[0])
        return closes


# Project settings (same ticker order as Part 2)
START = "2016-01-01"
END = "2026-11-01"  # Exclusive. Use "2026-12-01" for the same cutoff as Part 2.
TICKERS = ["JPM", "MSFT", "XOM", "COST", "JNJ"]
SECTORS = {
    "JPM": "Financials", "MSFT": "Information Technology", "XOM": "Energy",
    "COST": "Consumer Staples", "JNJ": "Health Care",
}


def main():
    # Daily stock returns
    # Start one month early so the first January return has a previous close.
    download_start = (pd.Timestamp(START) - pd.DateOffset(months=1)).strftime("%Y-%m-%d")
    run_time = datetime.now(timezone.utc)
    folder = Path(__file__).resolve().parent / "Part1_results" / run_time.strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    yf.set_tz_cache_location(str(folder / "yahoo_cache"))

    for attempt in range(3):
        try:
            all_prices = get_prices(TICKERS, download_start, END, use_cache=False)
            break
        except (OSError, ValueError) as error:
            if attempt == 2:
                raise
            print(f"Price download failed ({error}). Retrying...")
            time.sleep(2 * (attempt + 1))
    all_prices = validate_prices(all_prices, TICKERS, START, END)
    prices = all_prices.loc[START:]
    returns = (100 * np.log(all_prices / all_prices.shift(1))).loc[prices.index]
    print(f"Daily percentage log returns: {len(returns):,} dates, "
          f"{returns.index[0].date()} to {returns.index[-1].date()}")
    print(returns.head())

    # A. Check whether prices, log prices and daily returns are stationary
    tests = []
    for ticker in TICKERS:
        price = prices[ticker]
        log_price = np.log(price)
        tests.append(stationarity_row(ticker, "price", price))
        tests.append(stationarity_row(ticker, "log_price", log_price))
        tests.append(stationarity_row(ticker, "log_return_pct", returns[ticker]))
        # Repeat the price tests with a trend as a sensitivity check.
        tests.append(stationarity_row(ticker, "price", price, regression="ct"))
        tests.append(stationarity_row(ticker, "log_price", log_price, regression="ct"))

    stationarity = pd.DataFrame(tests)
    print("\nA. Stationarity tests at the 5% level")
    print(stationarity[["ticker", "series", "regression", "adf_p", "kpss_p_bound",
                        "kpss_p", "decision_5pct"]].to_string(index=False))

    # B. Compare the first ten autocorrelations for returns and squared returns
    correlations = []
    average_squared_acf = {}
    for ticker in TICKERS:
        daily = returns[ticker]
        for label, series in {"returns": daily, "squared_returns": daily ** 2}.items():
            coefficients = acf(series, nlags=10, fft=True)[1:]  # Skip lag zero.
            for lag, coefficient in enumerate(coefficients, start=1):
                correlations.append({"ticker": ticker, "series": label, "lag": lag,
                                     "acf": coefficient, "reference_band": 1.96 / np.sqrt(len(daily))})
            if label == "squared_returns":
                average_squared_acf[ticker] = coefficients.mean()

    acf_results = pd.DataFrame(correlations)
    print("\nB. Autocorrelations at lags 1 to 10")
    print(acf_results.pivot(index=["ticker", "series"], columns="lag", values="acf")
          .reindex(TICKERS, level="ticker").round(3).to_string())

    # C. Fit a constant-mean GARCH(1,1) for each stock
    garch_models = {}
    for ticker in TICKERS:
        model = fit_garch(returns[ticker])
        garch_models[ticker] = model
        print(f"\nGARCH(1,1) results for {ticker}")
        print(model.summary())

    # D. Compare annual volatility, persistence and shock half-life
    risk_by_ticker = {}
    parameters, diagnostics, sensitivities = [], [], []
    for ticker in TICKERS:
        daily = returns[ticker]
        model = garch_models[ticker]
        metrics = risk_metrics(model, daily)
        metrics.update(fit_details(model, daily), ticker=ticker,
                       mean_squared_acf_1_10=average_squared_acf[ticker])
        risk_by_ticker[ticker] = metrics

        parameters.extend(parameter_rows(ticker, model))
        diagnostics.extend(dependence_rows(ticker, daily, model.std_resid))
        # Refit after capping extreme returns to see how much they affect risk.
        low, high = daily.quantile([0.01, 0.99])
        capped = daily.clip(low, high)
        sensitivities.append({"ticker": ticker, "capped_days": int((daily != capped).sum()),
                              "lower_cap_pct": low, "upper_cap_pct": high,
                              **risk_metrics(fit_garch(capped), capped)})
        save_stock_results(ticker, daily, model, folder)
        plot_stock(ticker, prices[ticker], daily, model, metrics, folder)

    risk_summary = pd.DataFrame(risk_by_ticker.values())
    comparison = risk_summary.set_index("ticker")[[
        "sample_annual_vol_pct", "long_run_annual_vol_pct", "persistence",
        "half_life_days", "mean_squared_acf_1_10",
    ]].rename(columns={"sample_annual_vol_pct": "Sample vol (%)",
                       "long_run_annual_vol_pct": "GARCH vol (%)",
                       "persistence": "Persistence", "half_life_days": "Half-life (days)",
                       "mean_squared_acf_1_10": "Avg squared-return ACF"})
    print("\nPart 1 risk comparison")
    print(comparison.round(4).to_string())

    # Save the same tables and figures used by the project walkthrough.
    tables = {"stationarity": stationarity, "acf": acf_results,
              "garch_parameters": pd.DataFrame(parameters), "risk_summary": risk_summary,
              "winsorized_sensitivity": pd.DataFrame(sensitivities),
              "ljung_box": pd.DataFrame(diagnostics)}
    save_run(folder, run_time, all_prices, tables)
    print(f"\nSaved tables and figures in:\n{folder}")
    return garch_models, comparison


# Calculations used in the sections above
def stationarity_row(ticker, label, values, regression="c"):
    """Opposite nulls: ADF has a unit root; KPSS is stationary.

    Preserve KPSS boundary warnings because 0.01/0.10 are table limits,
    not exact p-values. ADF uses AIC lag selection, KPSS automatic bandwidth.
    """
    values = values.dropna()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        adf = adfuller(values, regression=regression, autolag="AIC")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        kp = kpss(values, regression=regression, nlags="auto")
    bound = "="
    if kp[1] <= 0.01:
        bound = "<="
    elif kp[1] >= 0.10:
        bound = ">="
    stationary = adf[1] < .05 and kp[1] >= .05
    nonstationary = adf[1] >= .05 and kp[1] < .05
    if stationary:
        decision = "supports stationarity"
    elif nonstationary:
        decision = "supports nonstationarity"
    else:
        decision = "mixed evidence"
    row = dict(ticker=ticker, series=label, regression=regression, n=len(values),
               adf_stat=adf[0], adf_p=adf[1], adf_lags=adf[2], adf_nobs=adf[3],
               kpss_stat=kp[0], kpss_p_bound=bound, kpss_p=kp[1], kpss_lags=kp[2],
               decision_5pct=decision, warnings=" | ".join(str(w.message) for w in caught))
    for name, value in adf[4].items():
        row["adf_critical_" + name] = value
    for name, value in kp[3].items():
        row["kpss_critical_" + name] = value
    return row


def fit_garch(values):
    """Gaussian quasi-MLE with robust standard errors; keep the required mean.

    rescale=False keeps mu in percent and omega in percent squared. Percent
    returns already have a suitable numerical scale. Reject failed fits.
    """
    model = arch_model(values, mean="Constant", vol="GARCH", p=1, q=1,
                       dist="normal", rescale=False)
    fit = model.fit(disp="off", cov_type="robust", options={"maxiter": 2000})
    if fit.convergence_flag != 0 or not np.isfinite(fit.params).all():
        raise RuntimeError(f"GARCH did not converge: {fit.optimization_result.message}")
    return fit


def risk_metrics(fit, values):
    omega = fit.params["omega"]
    persistence = fit.params["alpha[1]"] + fit.params["beta[1]"]
    finite_variance = 0 < persistence < 1
    variance = omega / (1 - persistence) if finite_variance else np.nan
    return {
        "persistence": persistence,
        "half_life_days": np.log(.5) / np.log(persistence) if finite_variance else np.nan,
        "long_run_variance_pct2": variance,
        "long_run_annual_vol_pct": np.sqrt(variance * TRADING_DAYS),
        "sample_annual_vol_pct": values.std(ddof=1) * np.sqrt(TRADING_DAYS),
    }


def fit_details(model, daily):
    terms = ["alpha[1]", "beta[1]"]
    persistence = model.params[terms].sum()
    # The uncertainty in alpha + beta also includes their covariance.
    se = np.sqrt(model.param_cov.loc[terms, terms].to_numpy().sum())
    return {"persistence_se": se, "persistence_ci_high": persistence + 1.96 * se,
            "persistence_ci_low": persistence - 1.96 * se, "n": len(daily),
            "convergence_flag": int(model.convergence_flag), "loglikelihood": model.loglikelihood,
            "max_abs_return_pct": daily.abs().max(), "extreme_date": str(daily.abs().idxmax().date())}


def parameter_rows(ticker, model):
    intervals = model.conf_int()
    return [{"ticker": ticker, "parameter": name, "estimate": estimate,
             "robust_se": model.std_err[name], "p_value": model.pvalues[name],
             "ci_low": intervals.loc[name, "lower"], "ci_high": intervals.loc[name, "upper"]}
            for name, estimate in model.params.items()]


def dependence_rows(ticker, daily, standardized):
    rows = []
    for label, series in {"returns": daily, "squared_returns": daily ** 2,
                          "standardized_residuals": standardized,
                          "squared_standardized_residuals": standardized ** 2}.items():
        test = acorr_ljungbox(series, lags=[10], return_df=True).iloc[0]
        rows.append({"ticker": ticker, "series": label, "lag": 10,
                     "lb_stat": test["lb_stat"], "lb_pvalue": test["lb_pvalue"]})
    return rows


# Data, figures and walkthrough files
def validate_prices(prices, tickers, start, end):
    """Check that all five stocks share valid prices over the project window."""
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError("The download did not contain daily prices.")
    if not prices.columns.is_unique or not set(tickers).issubset(prices.columns):
        raise ValueError(f"Expected one adjusted price column per ticker: {tickers}")

    prices = prices.loc[:, tickers].copy()
    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None).normalize()
    prices = prices.sort_index()
    if prices.index.hasnans or not prices.index.is_unique:
        raise ValueError("The download contains missing or duplicate trading dates.")
    prices = prices.loc[prices.index < end]
    if not np.isfinite(prices.to_numpy(dtype=float)).all() or (prices <= 0).any().any():
        raise ValueError("A ticker has missing or invalid prices. Check the download.")

    before = prices.index[prices.index < start]
    sample = prices.index[prices.index >= start]
    if before.empty or len(sample) < 100:
        raise ValueError("Need a prior close and at least 100 daily prices per stock.")
    if pd.Timestamp(start) - before[-1] > pd.Timedelta(days=7):
        raise ValueError("The prior close is too old to calculate the first daily return.")
    if pd.Timestamp(start) == pd.Timestamp("2016-01-01"):
        if (before[-1], sample[0]) != (pd.Timestamp("2015-12-31"), pd.Timestamp("2016-01-04")):
            raise ValueError("The project sample needs the December 31 close and January 4 return.")

    # Last U.S. trading sessions before the two assignment cutoffs.
    project_end_dates = {
        pd.Timestamp("2026-11-01"): pd.Timestamp("2026-10-30"),
        pd.Timestamp("2026-12-01"): pd.Timestamp("2026-11-30"),
    }
    cutoff = pd.Timestamp(end)
    if cutoff in project_end_dates and sample[-1] != project_end_dates[cutoff]:
        raise ValueError(f"Expected prices through {project_end_dates[cutoff].date()}, got {sample[-1].date()}.")
    if cutoff - sample[-1] > pd.Timedelta(days=7):
        raise ValueError(f"The last price ({sample[-1].date()}) falls well before the cutoff ({end}).")
    return prices


def plot_stock(ticker, prices, returns, fit, metrics, folder):
    """Show every transformation, first ten ACFs, and changing volatility."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for axis, values, label in zip(axes, [prices, np.log(prices), returns],
                                   ["Adjusted price ($)", "Log price", "Log return (%)"]):
        axis.plot(values.index, values, linewidth=.7)
        axis.set_ylabel(label)
        axis.grid(alpha=.2)
    axes[0].set_title(f"{ticker}: price to log price to log returns")
    fig.tight_layout()
    fig.savefig(folder / f"{ticker}_transformations.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    band = 1.96 / np.sqrt(len(returns))
    for axis, values, title in zip(axes, [returns, returns**2], ["Returns", "Squared returns"]):
        axis.bar(range(1, 11), acf(values, nlags=10, fft=True)[1:])
        axis.axhspan(-band, band, alpha=.15, color="gray")
        axis.axhline(0, color="black", linewidth=.5)
        axis.set_xticks(range(1, 11))
        axis.set_xlabel("Lag in trading days")
        axis.set_title(title)
    axes[0].set_ylabel("Autocorrelation")
    fig.suptitle(f"{ticker}: direction dependence versus volatility clustering")
    fig.tight_layout()
    fig.savefig(folder / f"{ticker}_acf.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10, 3.5))
    axis.plot(returns.index, fit.conditional_volatility * np.sqrt(TRADING_DAYS),
              linewidth=.8, label="Conditional volatility")
    long_run = metrics["long_run_annual_vol_pct"]
    if np.isfinite(long_run):
        axis.axhline(long_run, color="orange", linestyle="--", label="Model long-run volatility")
    axis.set_title(f"{ticker}: GARCH volatility")
    axis.set_ylabel("Annualized volatility (%)")
    axis.legend()
    axis.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(folder / f"{ticker}_volatility.png", dpi=160)
    plt.close(fig)


def save_stock_results(ticker, daily, model, folder):
    fitted = pd.DataFrame({"return_pct": daily, "conditional_vol_pct": model.conditional_volatility,
                           "standardized_residual": model.std_resid})
    fitted.to_json(folder / f"{ticker}_fitted_series.json", orient="table", date_format="iso", indent=2)
    (folder / f"{ticker}_model.txt").write_text(str(model.summary()), encoding="utf-8")


def save_run(folder, run_time, prices, tables):
    prices.to_json(folder / "downloaded_prices.json", orient="table", date_format="iso", indent=2)
    info = {"downloaded_utc": run_time.isoformat(), "start": START, "end_exclusive": END,
            "source": PRICE_SOURCE, "sectors": SECTORS, "return_formula": "100 * log(P[t] / P[t-1])",
            "annualization_days": TRADING_DAYS}
    (folder / "download_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    for name, table in tables.items():
        table.to_json(folder / f"{name}.json", orient="records", indent=2, double_precision=15)
        (folder / f"{name}.txt").write_text(table.to_string(index=False), encoding="utf-8")

    packages = ["numpy", "pandas", "scipy", "statsmodels", "arch", "matplotlib", "yfinance"]
    versions = {package: version(package) for package in packages}
    (folder / "package_versions.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")
    (folder / "HOW_TO_READ_RESULTS.txt").write_text(EXPLANATIONS, encoding="utf-8")


EXPLANATIONS = """HOW TO READ PART 1
Daily returns use 100 * log(current adjusted close / previous adjusted close).
The December price buffer supplies the starting close for the first January return.

A. Stationarity: ADF tests for a unit root. KPSS tests for stationarity.
At 5%, ADF p < .05 and KPSS p >= .05 support stationarity. A KPSS p of .01
or .10 is a table bound. The trend checks apply to prices and log prices.

B. Autocorrelation: lag k compares observations k trading days apart.
Squared returns measure the size of moves regardless of their direction.
Positive squared-return ACFs indicate clustering. The bands are approximate.

C. GARCH: mu is the daily mean, omega the variance intercept, alpha the
response to yesterday's squared shock, and beta the carryover of variance.
Standard errors are robust. P-values test individual coefficients against zero.

D. Risk comparison: persistence = alpha + beta. For 0 < persistence < 1,
half-life = log(.5) / log(persistence) trading days and long-run daily variance
= omega / (1 - persistence) in percent squared. Multiply daily volatility by
sqrt(252) for the annual scale. Near one, persistence makes both estimates sensitive.
The half-life describes a variance shock. It does not measure price recovery.

The lag-10 Ljung-Box checks describe dependence before and after fitting.
Capping returns at their 1st/99th percentiles tests sensitivity to large moves.
Use risk_summary to compare individual stocks, then incorporate expected returns
and covariances in the portfolio decision.
"""


if __name__ == "__main__":
    garch_models, comparison = main()
