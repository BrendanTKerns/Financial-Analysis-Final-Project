"""BUS 493 Part 3: portfolio optimization and stability.

Run from the repository root with: python scripts/04_P3_portfolio.py
Add --update to analyze the sample through November instead.
Requires numpy, pandas, scipy, matplotlib and yfinance (see requirements.txt).
"""
import argparse
import json
from pathlib import Path
from time import sleep

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np
import pandas as pd
from scipy.optimize import minimize

# The course helper is shared by the three parts in the repository.
# A copy downloaded by itself can also fetch adjusted closes directly.
try:
    from fda_utils import get_prices, to_monthly
except ModuleNotFoundError as error:
    if error.name != "fda_utils":
        raise
    import yfinance as yf

    def get_prices(tickers, start, end, use_cache=False):
        data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False, threads=False)
        if data.empty:
            raise ValueError("No prices from Yahoo Finance. Check the connection and try again.")
        closes = data["Close"]
        if isinstance(closes, pd.Series):
            closes = closes.to_frame(tickers[0])
        return closes.loc[:, tickers]

    def to_monthly(prices):
        return prices.resample(pd.offsets.MonthEnd()).last()


TICKERS = ["JPM", "MSFT", "XOM", "COST", "JNJ"]
SECTORS = dict(zip(TICKERS, ["Financials", "Information Technology", "Energy",
                             "Consumer Staples", "Health Care"]))
START = "2016-01-01"
END = "2026-11-01"         # Exclusive main cutoff, as in Part 1
UPDATE_END = "2026-12-01"  # Exclusive addendum cutoff, as in Part 2
RISK_FREE = 0.0            # Annual rate used consistently for all Sharpe comparisons
BOOTSTRAP_DRAWS = 500
SEED = 493


def analyze(monthly, folder, source, end):
    """Run each assignment section and save tables in the same ticker order as Part 2."""
    # A. Estimate expected returns and how the stocks move together.
    mean, cov = annual_inputs(monthly)
    means = pd.DataFrame({"Monthly mean": monthly.mean(), "Annual mean": mean})
    print(f"\nPart 3: {monthly.index[0]:%b %Y} through {monthly.index[-1]:%b %Y} "
          f"({len(monthly)} months). Annual risk-free rate: {RISK_FREE:.1%}.")
    print("\nA. Arithmetic mean simple returns")
    print(means.to_string(float_format="{:.2%}".format))
    print("\nAnnual covariance of decimal returns")
    print(cov.round(5))

    # B. Compare portfolios under the same rule: invest 100%, with no short sales.
    max_sharpe, min_variance = optimal_weights(mean, cov, RISK_FREE)
    equal = np.full(len(TICKERS), 1 / len(TICKERS))
    weights = pd.DataFrame({
        "Max Sharpe": max_sharpe, "Min variance": min_variance, "Equal weight": equal,
        "Half equal / half max Sharpe": (equal + max_sharpe) / 2,
    }, index=mean.index)
    performance = pd.DataFrame({
        name: portfolio_stats(weights[name], mean, cov) for name in weights
    }).T
    frontier = efficient_frontier(mean, cov, min_variance)
    print("\nB. Portfolio weights")
    print(weights.to_string(float_format="{:.2%}".format))
    print("\nEstimated portfolio performance, annualized")
    print(performance.to_string(formatters={"Annual return": "{:.2%}".format,
                                            "Annual volatility": "{:.2%}".format,
                                            "Sharpe": "{:.3f}".format}))

    # C. Refit the maximum-Sharpe portfolio within each chronological half.
    midpoint = len(monthly) // 2
    first, second = monthly.iloc[:midpoint], monthly.iloc[midpoint:]
    first_weights, _ = optimal_weights(*annual_inputs(first), RISK_FREE)
    second_weights, _ = optimal_weights(*annual_inputs(second), RISK_FREE)
    split = pd.DataFrame({"Full sample": max_sharpe, "First half": first_weights,
                          "Second half": second_weights}, index=mean.index)
    print(f"\nC. Split sample: {first.index[0]:%b %Y} to {first.index[-1]:%b %Y}, "
          f"then {second.index[0]:%b %Y} to {second.index[-1]:%b %Y}")
    print(split.to_string(float_format="{:.2%}".format))

    # D. Draw complete months so each stock keeps its relationship to the others.
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(BOOTSTRAP_DRAWS):
        months = rng.integers(0, len(monthly), size=len(monthly))
        sample = monthly.iloc[months]
        draw_weights, _ = optimal_weights(*annual_inputs(sample), RISK_FREE)
        draws.append(draw_weights)
    bootstrap = pd.DataFrame(draws, columns=mean.index)
    largest = weights["Max Sharpe"].idxmax()
    weight_sd = bootstrap.std(ddof=1)
    print(f"\nD. {largest} ({SECTORS[largest]}) is the largest full-sample holding "
          f"at {weights.loc[largest, 'Max Sharpe']:.2%}.")
    print(f"Across {len(bootstrap)} resamples, its weight SD is {100 * weight_sd[largest]:.2f} "
          "percentage points.")

    # Save numeric values as decimals, keeping full precision for later comparisons.
    folder.mkdir(parents=True, exist_ok=True)
    tables = {"monthly_returns": monthly, "means": means, "covariance_monthly": monthly.cov(),
              "covariance_annual": cov, "weights": weights, "performance": performance,
              "split_weights": split, "bootstrap_weights": bootstrap,
              "bootstrap_summary": pd.DataFrame({"Full-sample weight": weights["Max Sharpe"],
                                                  "Bootstrap mean": bootstrap.mean(),
                                                  "Bootstrap SD": weight_sd}),
              "frontier": frontier}
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv")
    info = {"source": source, "start": START, "end_exclusive": end, "months": len(monthly),
            "split": [[str(x.index[0].date()), str(x.index[-1].date())] for x in (first, second)],
            "annual_risk_free_rate": RISK_FREE, "draws": len(draws), "seed": SEED,
            "largest_holding": largest, "bootstrap_weight_sd_pp": float(100 * weight_sd[largest])}
    (folder / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    plot_frontier(frontier, mean, cov, performance, folder, monthly.index)
    print(f"\nSaved the tables and efficient frontier in {folder.resolve()}")
    return weights, performance, split, bootstrap


def monthly_stock_returns(end, snapshot=None):
    """Use December 2015's final close to calculate the January 2016 simple return."""
    start_with_buffer = (pd.Timestamp(START) - pd.DateOffset(months=1)).strftime("%Y-%m-%d")
    if snapshot is None:
        # One ticker at a time avoids simultaneous writes to Yahoo's local cache.
        stocks = []
        for ticker in TICKERS:
            for attempt in range(3):
                try:
                    stock = get_prices([ticker], start_with_buffer, end, use_cache=False)
                    if stock[ticker].dropna().empty:
                        raise ValueError(f"No adjusted closes for {ticker}.")
                    stocks.append(stock[ticker])
                    break
                except (OSError, ValueError) as error:
                    if attempt == 2:
                        raise RuntimeError(f"Could not download {ticker}: {error}") from error
                    sleep(2 * (attempt + 1))
        prices = pd.concat(stocks, axis=1)
        source = "Yahoo Finance adjusted daily closes"
    else:
        prices = pd.read_json(snapshot, orient="table")
        source = f"Yahoo Finance adjusted closes from {snapshot.name}"
    prices = prices.loc[:, TICKERS].copy()
    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None).normalize()
    prices = prices.sort_index()
    prices = prices.loc[(prices.index >= start_with_buffer) & (prices.index < end)]
    if prices.empty or not prices.index.is_unique or not np.isfinite(prices).all().all() or (prices <= 0).any().any():
        raise ValueError("Expected a complete, positive adjusted price for each ticker on each trading date.")
    # Check the actual trading date before resampling labels it as calendar month-end.
    last_session = {END: "2026-10-30", UPDATE_END: "2026-11-30"}[end]
    if prices.index[-1] != pd.Timestamp(last_session):
        raise ValueError(f"Expected prices through {last_session}, received {prices.index[-1].date()}.")
    if pd.Timestamp("2015-12-31") not in prices.index:
        raise ValueError("The December 31, 2015 starting close is missing.")
    monthly = to_monthly(prices).pct_change(fill_method=None).loc[START:]
    months = pd.period_range(START, pd.Timestamp(end) - pd.Timedelta(days=1), freq="M")
    if not monthly.index.to_period("M").equals(months) or monthly.isna().any().any():
        raise ValueError("A complete common monthly sample is required for all five stocks.")
    return monthly.rename_axis("Month"), source


def portfolio_stats(weights, mean, cov):
    annual_return = float(weights @ mean)
    annual_vol = float(np.sqrt(weights @ cov @ weights))
    return {"Annual return": annual_return, "Annual volatility": annual_vol,
            "Sharpe": (annual_return - RISK_FREE) / annual_vol}


def annual_inputs(monthly):
    """Annualize arithmetic monthly means and the sample covariance together."""
    if len(monthly) < 2 or not np.isfinite(monthly.to_numpy(dtype=float)).all():
        raise ValueError("Use at least two complete months of returns for every stock.")
    return 12 * monthly.mean(), 12 * monthly.cov()


def _minimum_variance(covariance, start, constraints):
    """Minimize portfolio variance subject to nonnegative holdings and the given equalities."""
    # Scaling the objective keeps solver precision similar across samples.
    scale = covariance.diagonal().max()
    if scale <= 0:
        raise ValueError("Portfolio risk requires variation in monthly returns.")
    matrix = covariance / scale
    result = minimize(
        lambda w: w @ matrix @ w, start, jac=lambda w: 2 * matrix @ w,
        method="SLSQP", bounds=[(0, None)] * len(start), constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = result.x
    if (not result.success or not np.isfinite(w).all() or w.min() < -1e-8
            or any(abs(c["fun"](w)) > 1e-7 for c in constraints)):
        raise RuntimeError(f"Portfolio optimization failed: {result.message}")
    return np.maximum(w, 0)


def _equality(coefficients, target):
    return {"type": "eq", "fun": lambda w: coefficients @ w - target,
            "jac": lambda w: coefficients}


def optimal_weights(mean, cov, rf):
    """Return maximum-Sharpe and global minimum-variance weights in ticker order."""
    mu = mean.to_numpy()
    matrix = cov.loc[mean.index, mean.index].to_numpy()
    ones = np.ones(len(mu))
    equal = ones / len(mu)
    gmv = _minimum_variance(matrix, equal, [_equality(ones, 1)])
    gmv = gmv / gmv.sum()
    if gmv @ matrix @ gmv <= matrix.diagonal().max() * 1e-14:
        raise ValueError("A feasible portfolio has essentially zero variance; check the sample.")

    excess = mu - rf
    if excess.max() > 0:
        # With positive excess return, maximizing Sharpe is equivalent to
        # minimizing variance at a fixed excess return, then scaling weights to 100%.
        scaled_excess = excess / excess.max()
        start = np.zeros(len(mu))
        start[excess.argmax()] = 1
        holdings = _minimum_variance(matrix, start, [_equality(scaled_excess, 1)])
        tangency = holdings / holdings.sum()
    else:
        # With all excess returns nonpositive, diversification cannot improve
        # on the largest individual Sharpe ratio (portfolio SD <= weighted SD).
        tangency = np.zeros(len(mu))
        tangency[np.argmax(excess / np.sqrt(matrix.diagonal()))] = 1
    return tangency, gmv


def efficient_frontier(mean, cov, gmv_weights):
    """Trace the efficient branch from minimum variance to maximum expected return."""
    mu = mean.to_numpy()
    matrix = cov.loc[mean.index, mean.index].to_numpy()
    ones = np.ones(len(mu))
    budget = _equality(ones, 1)
    low, high = gmv_weights @ mu, mu.max()
    portfolios = [gmv_weights]
    if high - low > 1e-12:
        # At the top endpoint only stocks with the highest mean are eligible.
        highest = mu == high
        top = np.zeros(len(mu))
        eligible = ones[highest]
        top[highest] = _minimum_variance(matrix[np.ix_(highest, highest)],
                                         eligible / eligible.sum(), [_equality(eligible, 1)])
        return_scale = (mu - low) / (high - low)
        for fraction in np.linspace(0, 1, 51)[1:-1]:
            start = (1 - fraction) * gmv_weights + fraction * top
            weights = _minimum_variance(matrix, start, [budget, _equality(return_scale, fraction)])
            portfolios.append(weights)
        portfolios.append(top)

    weights = np.asarray(portfolios)
    frontier = pd.DataFrame(weights, columns=mean.index)
    frontier.insert(0, "Annual volatility", np.sqrt(np.sum((weights @ matrix) * weights, axis=1)))
    frontier.insert(0, "Annual return", weights @ mu)
    return frontier


def plot_frontier(frontier, mean, cov, performance, folder, dates):
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    ax.plot(frontier["Annual volatility"], frontier["Annual return"],
            color="#087F86", linewidth=2.6, label="Efficient frontier")
    stock_vol = np.sqrt(np.diag(cov))
    ax.scatter(stock_vol, mean, color="#263B50", s=40)
    for ticker, volatility in zip(mean.index, stock_vol):
        ax.annotate(ticker, (volatility, mean[ticker]), xytext=(6, 5),
                    textcoords="offset points", color="#263B50", fontweight="bold")
    for name, marker, color in [("Max Sharpe", "*", "#AC4A12"),
                                ("Min variance", "s", "#365C94"),
                                ("Equal weight", "x", "#5B6872"),
                                ("Half equal / half max Sharpe", "D", "#A6802E")]:
        row = performance.loc[name]
        ax.scatter(row["Annual volatility"], row["Annual return"], s=90,
                   marker=marker, color=color, label=name, zorder=4)
    ax.set_title(f"Five-stock efficient frontier, {dates[0]:%b %Y} – {dates[-1]:%b %Y}", loc="left")
    ax.set(xlabel="Annualized volatility", ylabel="Estimated annual return")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.xaxis.set_major_locator(MultipleLocator(.02))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.margins(x=.14, y=.16)
    ax.grid(alpha=.18)
    ax.legend(loc="best", fontsize=9)
    fig.savefig(folder / "efficient_frontier.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true", help="Include November 2026.")
    parser.add_argument("--prices", type=Path, help="Optional Part 1 format price snapshot for an offline run.")
    parser.add_argument("--output", type=Path, help="Optional results directory.")
    args = parser.parse_args()
    end = UPDATE_END if args.update else END
    here = Path(__file__).resolve().parent
    root = here.parent if here.name == "scripts" else here
    folder = args.output or root / "results" / "part3" / ("november_update" if args.update else "main")
    monthly, source = monthly_stock_returns(end, args.prices)
    weights, performance, split_weights, bootstrap_weights = analyze(monthly, folder, source, end)
