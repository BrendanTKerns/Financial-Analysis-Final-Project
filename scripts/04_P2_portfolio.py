
"""
Build the efficient frontier and check the stability of portfolio weights.

Deliverable 1 starter. Analysis implementation is pending.
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
#from linearmodels.asset_pricing import LinearFactorModel
import fda_data
from fda_utils import monthly_returns
from fda_utils import assign_tickers, monthly_returns, load_ff_factors
from fda_utils import get_prices, summarize_performance, TRADING_DAYS
import scipy.optimize as sco
import cvxpy as cp
import quantstats as qs
from scipy.cluster import hierarchy


def monthly_stock_returns(tickers, start, end):
    returns = monthly_returns(tickers, start, end)
    returns.index = returns.index.to_period("M")
    return returns


START = "2016-01-01"
END = "2026-12-01"

TICKERS = ["JPM", "MSFT", "XOM", "COST", "JNJ"]


# Monthly stock returns
returns = monthly_returns(TICKERS, START, END)

ff = load_ff_factors(freq="monthly")
ff = ff.loc[
    (ff.index >= START) &
    (ff.index <= END)
]

print(ff.head())

returns = returns.join(ff["RF"], how="inner")

# Calculate excess returns for each stock
for ticker in TICKERS:
    returns[f"{ticker}_excess"] = returns[ticker] - returns["RF"]

print(returns.head())


# Fama-French Three-Factor Data
ff3 = load_ff_factors(freq="monthly")
ff3 = ff3.loc[
    (ff3.index >= START) &
    (ff3.index <= END)
]

ff3 = ff3.rename(columns={"Mkt-RF": "MKT"})

print(ff3.head())


# Prepare data for both CAPM and FF3
ff3_data = {}

for ticker in TICKERS:

    stock_returns = monthly_returns(ticker, START, END)[ticker]

    data = ff3.join(stock_returns, how="inner")

    data["excess"] = data[ticker] - data["RF"]

    ff3_data[ticker] = data


# CAPM for all five stocks
# Uses Fama-French MKT (Mkt-RF)

capm_models = {}

for ticker in TICKERS:

    data = ff3_data[ticker]

    capm = smf.ols(
        "excess ~ MKT",
        data=data
    ).fit()

    capm_models[ticker] = capm

    print(f"\nCAPM Results: {ticker}")
    print(capm.summary())


# CAPM Expected Returns

print("\nA2: CAPM Expected Returns")

capm_required_returns = {}

for ticker in TICKERS:

    data = ff3_data[ticker]

    beta = capm_models[ticker].params["MKT"]

    # Annualize monthly RF and market premium
    ann_rf = data["RF"].mean() * 12
    ann_mkt = data["MKT"].mean() * 12

    expected_return = ann_rf + (beta * ann_mkt)

    capm_required_returns[ticker] = expected_return

    print(
        f"{ticker}: Beta = {beta:.4f}, "
        f"Expected Return = {expected_return:.4%}"
    )


# FF3 regression for all five stocks

ff3_models = {}

for ticker in TICKERS:

    data = ff3_data[ticker]

    ff3_model = smf.ols(
        "excess ~ MKT + SMB + HML",
        data=data
    ).fit()

    ff3_models[ticker] = ff3_model

    print(f"\nFama-French Three-Factor Results: {ticker}")
    print(ff3_model.summary())


# Fama-French Required Returns

print("\nB3: Fama-French Required Returns")

ff3_required_returns = {}

for ticker in TICKERS:

    data = ff3_data[ticker]
    ff3_model = ff3_models[ticker]

    # Average monthly factors
    avg_factors = data[["RF", "MKT", "SMB", "HML"]].mean()

    # Annualize monthly averages
    ann_factors = avg_factors * 12

    # Retrieve regression coefficients
    b = ff3_model.params["MKT"]
    s = ff3_model.params["SMB"]
    h = ff3_model.params["HML"]

    # Calculate each factor's annual contribution
    market_contribution = b * ann_factors["MKT"]
    smb_contribution = s * ann_factors["SMB"]
    hml_contribution = h * ann_factors["HML"]

    # Calculate annual required return
    required_return = (
        ann_factors["RF"]
        + market_contribution
        + smb_contribution
        + hml_contribution
    )

    ff3_required_returns[ticker] = required_return

    print(f"\n{ticker}:")
    print(f"Annual RF: {ann_factors['RF']:.4%}")
    print(f"Annual MKT-RF: {ann_factors['MKT']:.4%}")
    print(f"Annual SMB: {ann_factors['SMB']:.4%}")
    print(f"Annual HML: {ann_factors['HML']:.4%}")

    print(f"Market contribution: {market_contribution:.4%}")
    print(f"SMB contribution: {smb_contribution:.4%}")
    print(f"HML contribution: {hml_contribution:.4%}")

    print(f"FF3 Required Return: {required_return:.4%}")


# CAPM vs. Fama-French Required Return Comparison

comparison = pd.DataFrame({
    "CAPM Required Return": capm_required_returns,
    "FF3 Required Return": ff3_required_returns
})

comparison["Difference"] = (
    comparison["FF3 Required Return"]
    - comparison["CAPM Required Return"]
)

print("\nCAPM vs. Fama-French Comparison")

print(comparison.to_string(
    formatters={
        "CAPM Required Return": "{:.4%}".format,
        "FF3 Required Return": "{:.4%}".format,
        "Difference": "{:+.4%}".format
    }
))
