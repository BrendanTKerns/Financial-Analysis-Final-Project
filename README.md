# BUS 493 Financial Analysis Final Project

## Part 1 risk and volatility

[Download or open the Part 1 Python file](scripts/02_P1_diagnostics_garch.py). This standalone version downloads the five stocks' adjusted prices directly from Yahoo Finance and runs the complete analysis.

[Open the walkthrough](Part1_Walkthrough.ipynb) for explanations and interactive examples using the new results. See [README.txt](README.txt) for details.

### Run Part 1

Install the packages in your Python environment:

```text
python -m pip install yfinance numpy pandas scipy statsmodels arch matplotlib
```

From the repository root, run:

```text
python scripts/02_P1_diagnostics_garch.py
```

You can also open that Python file in Spyder or VS Code and run it directly. Internet access is required. The script downloads all its inputs, calculates the tests and models, and creates all 15 graphs in one run. No CSV files or preliminary scripts are needed.

Each run creates a dated folder under `scripts/Part1_results/` with text tables, JSON results, the downloaded price snapshot, and PNG graphs. If you save the Python file elsewhere, its results folder is created beside that file.

The main sample starts January 1, 2016 and ends before November 1, 2026. For the November addendum, change `END` near the top of the script to `"2026-12-01"`. Historical adjusted prices may change with new Yahoo downloads.

### Interpret the results

Start with `HOW_TO_READ_RESULTS.txt` in the new run folder. It explains the stationarity tests, autocorrelations, GARCH parameters, risk measures, and limitations. The notebook reads that same run's JSON files and displays its graphs.

The November 24 reference results in the repository's original `results/` folder used the earlier fixed data snapshot. The current standalone run saves its outputs in the dated folder described above.

Brendan codes and analyzes Part 1. Chi codes and analyzes Part 2. Brendan codes Part 3, and both partners interpret its results and agree on the allocation.

## Part 3 portfolio optimization

Run `python scripts/04_P3_portfolio.py` from the repository root for the original sample, or add `--update` to include November 2026. The script fetches adjusted prices for all five stocks, estimates a long-only frontier, and tests the maximum-Sharpe allocation across two time periods and 500 bootstrap samples.

[Open the Part 3 script](scripts/04_P3_portfolio.py) or [read the portfolio comparison, candidate allocation and November update](results/part3/Analysis.md).
