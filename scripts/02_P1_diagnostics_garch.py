"""
BUS 493 Part 1 - Risk and volatility, standalone version.

Install packages once in the Python environment you use to run this file:
    python -m pip install yfinance numpy pandas scipy statsmodels arch matplotlib

Then run this file in Spyder, VS Code, or a terminal:
    python scripts/02_P1_diagnostics_garch.py

The script downloads adjusted prices directly from Yahoo Finance.
It needs internet access. It reads no local data files and requires no CSVs.
Each run saves text tables, JSON data/results, and PNG figures in a dated
Part1_results folder beside this file.

The main assignment cutoff is November 1, 2026 (exclusive).
For the November update, change END to "2026-12-01".
"""
from pathlib import Path
import importlib.metadata
import json
import warnings
import time
from datetime import datetime, timezone
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from arch import arch_model
from statsmodels.tsa.stattools import adfuller, kpss, acf
from statsmodels.stats.diagnostic import acorr_ljungbox

TRADING_DAYS = 252

STOCKS = {
    "MSFT": "Information Technology",
    "JPM": "Financials",
    "XOM": "Energy",
    "COST": "Consumer Staples",
    "JNJ": "Health Care",
}
START = "2016-01-01"
END = "2026-11-01"  # Exclusive: keep the original assignment cutoff by default.
DOWNLOAD_START = "2015-12-01"  # Prior close for the first January return.


def download_prices():
    """Download each adjusted Close and verify that the dates agree.

    auto_adjust=True makes Close split/dividend adjusted. Download one ticker
    at a time, then explicitly handle the MultiIndex returned by yfinance.
    Retry temporary failures; never silently substitute a different data set.
    """
    series = []
    for ticker in STOCKS:
        raw = None
        last_error = "empty response"
        for attempt in range(3):
            try:
                raw = yf.download(ticker, start=DOWNLOAD_START, end=END,
                                  auto_adjust=True, progress=False, threads=False,
                                  keepna=True, timeout=30)
                if raw is not None and not raw.empty:
                    break
            except Exception as error:
                last_error = str(error)
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
        if raw is None or raw.empty:
            raise RuntimeError(f"Yahoo download failed for {ticker}: {last_error}. Check internet access and try again later.")
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):
            close = close[ticker]
        close = close.rename(ticker)
        close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
        if not close.index.is_unique:
            raise ValueError(f"Duplicate price dates for {ticker}.")
        close = close.sort_index()
        if not np.isfinite(close.to_numpy()).all() or (close <= 0).any():
            raise ValueError(f"Missing or invalid prices returned for {ticker}; inspect the download.")
        series.append(close)
        print(f"Downloaded {ticker}: {len(close):,} prices")
    prices = pd.concat(series, axis=1)
    if prices.isna().any().any():
        raise ValueError("Trading dates differ across stocks. Investigate missing prices before fitting models.")
    prices = prices.loc[(prices.index >= DOWNLOAD_START) & (prices.index < END)]
    if not (prices.index < START).any():
        raise ValueError("A December starting close is required for the first January return.")
    return prices


def plot_stock(ticker, prices, returns, fit, folder):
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
    long_run = risk_metrics(fit, returns)["long_run_annual_vol_pct"]
    if np.isfinite(long_run):
        axis.axhline(long_run, color="orange", linestyle="--", label="Model long-run volatility")
    axis.set_title(f"{ticker}: GARCH volatility")
    axis.set_ylabel("Annualized volatility (%)")
    axis.legend()
    axis.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(folder / f"{ticker}_volatility.png", dpi=160)
    plt.close(fig)


EXPLANATIONS = """HOW TO READ PART 1
Prices -> log prices -> percentage log returns
Taking logs changes scale; differencing log prices measures proportional changes.
Return = 100 * log(today's adjusted price / previous adjusted price).
December starting prices let us calculate the first January return.

ADF null: a unit root. A small p-value rejects it.
KPSS null: stationarity. A small p-value rejects stationarity.
At 5%, ADF p < .05 plus KPSS p >= .05 supports stationarity.
The tests also run on price/log-price levels with a trend as a sensitivity check.
KPSS p-values of .01 and .10 are table bounds, not exact values.
These tests do not prove stable tails or rule out structural breaks.

ACF at lag k compares observations k trading days apart.
Squared returns remove the sign and emphasize large moves.
Positive squared-return ACF indicates clustering of large moves.
The shaded bands are approximate white-noise reference bands, not joint inference.
Ljung-Box tests are approximate diagnostics under changing variance and after fitting.

GARCH mean: r[t] = mu + epsilon[t]
GARCH variance: h[t] = omega + alpha*epsilon[t-1]^2 + beta*h[t-1]
mu is average percentage daily log return.
omega is the daily variance baseline in percent squared.
alpha controls the response to yesterday's squared surprise.
beta carries yesterday's conditional variance forward.
Robust SEs describe parameter uncertainty. P-values test a zero coefficient.

Persistence = alpha + beta
Half-life = log(.5)/log(persistence), in trading days
Long-run daily variance = omega/(1-persistence), in percent squared
Long-run annual volatility = sqrt(long-run daily variance*252), in percent
Sample annual volatility = sample SD(daily percentage returns)*sqrt(252)
Finite long-run variance requires persistence below one.
Near one, half-life and long-run variance are especially uncertain.

Standardized residual = surprise / fitted daily volatility.
Autocorrelated squared standardized residuals indicate remaining volatility dependence.
Capping the lowest/highest 1% of returns is only a sensitivity exercise.
The main model uses all returns, including genuine large shocks.

Compare stocks using volatility levels, squared-return ACF, and shock half-lives.
One company per sector does not establish sector-wide risk rankings.
Exact portfolio weights also require covariance and expected-return work in Part 3.
The fit is retrospective, not an out-of-sample trading test.

Files
*_model.txt: complete GARCH estimates and robust inference
stationarity.txt, acf.txt, garch_parameters.txt: full numerical tables
risk_summary.txt: cross-stock risk comparison
winsorized_sensitivity.txt: original versus capped-return sensitivity
ljung_box.txt: raw and standardized-residual dependence diagnostics
downloaded_prices.json, download_info.json: this run's inputs and metadata
PNG figures: transformations, side-by-side ACFs, and GARCH volatility for each stock
JSON tables: machine-readable versions; they are outputs, not required inputs.

References
https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html
https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html
https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.kpss.html
https://arch.readthedocs.io/en/stable/univariate/univariate_volatility_modeling.html
"""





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
    decision = "supports stationarity" if stationary else "supports nonstationarity" if nonstationary else "mixed evidence"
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


def main():
    run_time = datetime.now(timezone.utc)
    RESULTS = Path(__file__).resolve().parent / "Part1_results" / run_time.strftime("%Y%m%d_%H%M%S")
    RESULTS.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(RESULTS / "yahoo_cache"))
    print("STOCKS AND SECTORS")
    print(pd.Series(STOCKS, name="Sector").rename_axis("Ticker").to_string())
    print(f"\nDownloading prices directly from Yahoo Finance. Main cutoff: {END}")
    all_prices = download_prices()
    prices = all_prices.loc[all_prices.index >= START]
    # Compute returns first, then trim, to keep the first January return.
    returns = (100 * np.log(all_prices / all_prices.shift(1))).loc[prices.index]
    if returns.isna().any().any() or len(prices) < 100:
        raise ValueError("Insufficient complete prices or missing starting close.")
    print(f"{len(prices):,} daily observations, {prices.index[0].date()} through {prices.index[-1].date()}")
    all_prices.to_json(RESULTS / "downloaded_prices.json", orient="table", date_format="iso", indent=2)
    metadata = {"downloaded_utc": run_time.isoformat(), "start": START, "end_exclusive": END,
                "source": "Yahoo Finance via yfinance, auto_adjust=True", "sectors": STOCKS,
                "return_formula": "100 * log(P[t] / P[t-1])", "annualization_days": TRADING_DAYS}
    (RESULTS / "download_info.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    tests, correlations, parameters, summaries, sensitivities, diagnostics = [], [], [], [], [], []
    for ticker in prices:
        values = returns[ticker]
        transformations = {"price": prices[ticker], "log_price": np.log(prices[ticker]), "log_return_pct": values}
        for label, transformed in transformations.items():
            tests.append(stationarity_row(ticker, label, transformed))
        # A trend specification checks whether rejecting level stationarity
        # simply reflects a deterministic trend in the price/log-price series.
        for label in ["price", "log_price"]:
            tests.append(stationarity_row(ticker, label, transformations[label], regression="ct"))
        for label, transformed in {"returns": values, "squared_returns": values ** 2}.items():
            coefficients = acf(transformed, nlags=10, fft=True)
            for lag in range(1, 11):
                correlations.append(dict(ticker=ticker, series=label, lag=lag,
                                         acf=coefficients[lag], reference_band=1.96 / np.sqrt(len(values))))
        fit = fit_garch(values)
        for param in fit.params.index:
            parameters.append(dict(ticker=ticker, parameter=param, estimate=fit.params[param],
                                   robust_se=fit.std_err[param], p_value=fit.pvalues[param],
                                   ci_low=fit.conf_int().loc[param, "lower"],
                                   ci_high=fit.conf_int().loc[param, "upper"]))
        metrics = risk_metrics(fit, values)
        covariance = fit.param_cov.loc[["alpha[1]", "beta[1]"], ["alpha[1]", "beta[1]"]]
        metrics["persistence_se"] = np.sqrt(covariance.to_numpy().sum())
        metrics["persistence_ci_high"] = metrics["persistence"] + 1.96 * metrics["persistence_se"]
        metrics["persistence_ci_low"] = metrics["persistence"] - 1.96 * metrics["persistence_se"]
        metrics.update(ticker=ticker, n=len(values), convergence_flag=int(fit.convergence_flag),
                       loglikelihood=fit.loglikelihood, max_abs_return_pct=values.abs().max(),
                       extreme_date=str(values.abs().idxmax().date()))
        # These Ljung-Box p-values are descriptive. Standard white-noise
        # inference for raw returns is imperfect under heteroskedasticity.
        for label, transformed in {"returns": values, "squared_returns": values ** 2,
                                   "standardized_residuals": fit.std_resid,
                                   "squared_standardized_residuals": fit.std_resid ** 2}.items():
            lb = acorr_ljungbox(transformed, lags=[10], return_df=True).iloc[0]
            diagnostics.append(dict(ticker=ticker, series=label, lag=10,
                                    lb_stat=lb["lb_stat"], lb_pvalue=lb["lb_pvalue"]))
        metrics["mean_squared_acf_1_10"] = np.mean(acf(values ** 2, nlags=10, fft=True)[1:])
        # Only a sensitivity exercise: cap the lowest/highest 1% and refit.
        # The main estimate always uses the complete unmodified return series.
        low, high = values.quantile([.01, .99])
        capped = values.clip(lower=low, upper=high)
        capfit = fit_garch(capped)
        sensitivities.append(dict(ticker=ticker, capped_days=int((values != capped).sum()),
                                  lower_cap_pct=low, upper_cap_pct=high,
                                  **risk_metrics(capfit, capped)))
        summaries.append(metrics)
        pd.DataFrame({"return_pct": values, "conditional_vol_pct": fit.conditional_volatility,
                      "standardized_residual": fit.std_resid}).to_json(RESULTS / f"{ticker}_fitted_series.json", orient="table", date_format="iso", indent=2)
        (RESULTS / f"{ticker}_model.txt").write_text(str(fit.summary()), encoding="utf-8")
        print(f"\n{ticker} GARCH(1,1)")
        print(fit.summary())
        print({k: round(float(metrics[k]), 4) for k in ["persistence", "half_life_days", "sample_annual_vol_pct", "long_run_annual_vol_pct"]})
        plot_stock(ticker, prices[ticker], values, fit, RESULTS)
    for name, rows in [("stationarity", tests), ("acf", correlations), ("garch_parameters", parameters),
                       ("risk_summary", summaries), ("winsorized_sensitivity", sensitivities), ("ljung_box", diagnostics)]:
        frame = pd.DataFrame(rows)
        frame.to_json(RESULTS / (name + ".json"), orient="records", indent=2, double_precision=15)
        (RESULTS / (name + ".txt")).write_text(frame.to_string(index=False), encoding="utf-8")
    versions = {}
    for package in ["numpy", "pandas", "scipy", "statsmodels", "arch", "matplotlib", "yfinance"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed (optional for this analysis script)"
    (RESULTS / "package_versions.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")
    risk = pd.DataFrame(summaries).set_index("ticker")
    print("\nRISK COMPARISON")
    print(risk[["sample_annual_vol_pct", "persistence", "half_life_days", "long_run_annual_vol_pct"]].round(3).to_string())
    print("\nSTATIONARITY CHECKS (ADF rejects a unit root when p < 0.05; KPSS rejects stationarity when p < 0.05)")
    print(pd.DataFrame(tests)[["ticker", "series", "regression", "adf_p", "kpss_p_bound", "kpss_p", "decision_5pct"]].to_string(index=False))
    (RESULTS / "HOW_TO_READ_RESULTS.txt").write_text(EXPLANATIONS, encoding="utf-8")
    print(f"\nCompleted. Results and PNG graphs are saved in:\n{RESULTS}")


if __name__ == "__main__":
    main()

