BUS 493 Part 1 - Risk and volatility
Brendan Kerns and Chi Innis

START HERE
Open scripts/02_P1_diagnostics_garch.py in your Python editor and run it.
The standalone file downloads prices directly from Yahoo Finance. Internet
access is required. You can save the file in any folder and run it there.

SETUP
Install packages in the Python environment used by your editor:
  python -m pip install yfinance numpy pandas scipy statsmodels arch matplotlib

From the repository root, run:
  python scripts/02_P1_diagnostics_garch.py

This one command downloads the data, runs all Part 1 calculations, and
generates all 15 graphs. No CSV inputs or other scripts are required.

SAMPLE
MSFT (Information Technology), JPM (Financials), XOM (Energy),
COST (Consumer Staples), JNJ (Health Care).
START is 2016-01-01. END is 2026-11-01, exclusive.
The download also includes December 2015 prices for the first January return.
For the November addendum, change END to "2026-12-01".
Keep the original run and update as separately dated output folders.

OUTPUTS
Each run creates Part1_results/<UTC date and time>/ beside the Python file.
Inside the repository, that is scripts/Part1_results/<UTC date and time>/.

HOW_TO_READ_RESULTS.txt - explanations of each method and result
downloaded_prices.json - adjusted prices used for this run
download_info.json - source, date range, retrieval time, and settings
stationarity.txt and .json - ADF/KPSS statistics, p-values, lags, conclusions
acf.txt and .json - first ten return and squared-return autocorrelations
garch_parameters.txt and .json - estimates, robust standard errors, p-values
risk_summary.txt and .json - volatility, persistence, and half-life comparisons
winsorized_sensitivity.txt and .json - sensitivity to extreme returns
ljung_box.txt and .json - dependence diagnostics
<ticker>_model.txt - full GARCH estimation summary
<ticker>_fitted_series.json - returns, fitted volatility, standardized residuals
<ticker>_transformations.png - price, log price, and daily log returns
<ticker>_acf.png - return and squared-return ACF side by side
<ticker>_volatility.png - fitted annualized GARCH volatility through time
package_versions.json - packages used in this run

Part1_Walkthrough.ipynb runs the standalone script once, reads that run's
JSON files, and explains the calculations. Run its cells in order from
the repository root. Its displayed results are generated when you run it.

METHOD CHOICES
ADF with a constant and AIC-selected lag length; KPSS with a constant and
automatic bandwidth. Trend versions also test price and log-price levels.
GARCH(1,1) uses 100 * log(P[t]/P[t-1]), a constant mean, normal innovations,
and robust standard errors. Annualization uses 252 trading days.
The main estimates use all returns. Capping at the 1st/99th percentiles
is a sensitivity check. Consult the guide before interpreting uncertainty.

PROJECT REFERENCE FILES
The original data/, results/, figures/, 01_get_data.py, 05_figures.py,
and part1_report.py document the earlier CSV-based workflow.
The current Part 1 entry point is the standalone 02 script above.
The earlier explanation PDF remains available in the project chat.

ROLES
Brendan prepares price/return data and codes and analyzes Part 1.
Chi prepares factor data and codes and analyzes Part 2.
Brendan writes Part 3 code. Both interpret its results and agree on allocation.
See AI_USE_LOG.txt for the recorded development assistance.
