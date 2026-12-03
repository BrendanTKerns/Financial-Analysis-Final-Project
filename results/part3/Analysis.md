# Part 3 — Portfolio choice

**Candidate for Brendan and Chi to discuss.** Use half of the equal-weight portfolio and half of the maximum-Sharpe portfolio. That gives Microsoft, the largest holding, **26.43%**. Its maximum-Sharpe weight moved from 71.23% to 18.73% across the two halves of the sample. Averaging the two allocation rules cuts the portfolio's exposure to changes in any single estimated weight by half. The team can decide whether the reduction in concentration is worth the small decrease in estimated Sharpe.

## What each approach would hold

January 2016 through October 2026, 130 monthly observations. Each portfolio is fully invested, uses the same five stocks and allows only nonnegative weights. Each company represents one sector, so each stock weight is also its sector weight **within this portfolio**.

| Stock | Sector | Max Sharpe | Min variance | Equal weight | Candidate blend |
|---|---|---:|---:|---:|---:|
| JPM | Financials | 10.84% | 5.45% | 20.00% | 15.42% |
| MSFT | Information Technology | 32.86% | 22.65% | 20.00% | 26.43% |
| XOM | Energy | 6.33% | 6.98% | 20.00% | 13.17% |
| COST | Consumer Staples | 24.56% | 18.71% | 20.00% | 22.28% |
| JNJ | Health Care | 25.40% | 46.22% | 20.00% | 22.70% |

The exact weights sum to 100% in every column. Displayed percentages use two decimal places. [Full-precision weights](main/weights.csv)

| Portfolio | Estimated annual return | Annualized volatility | Sharpe ratio |
|---|---:|---:|---:|
| Max Sharpe | 19.85% | 13.85% | 1.433 |
| Min variance | 17.84% | 13.13% | 1.359 |
| Equal weight | 19.12% | 14.34% | 1.333 |
| Candidate blend | 19.48% | 13.85% | 1.407 |

The blend takes 6.43 percentage points off Microsoft’s maximum-Sharpe weight. In this sample, that costs about 0.37 percentage points of estimated annual return, while volatility rounds to 13.85% for both. The estimated Sharpe falls from 1.433 to 1.407. Minimum variance offers the lowest volatility, but puts 46.22% in a single health care company. [Portfolio estimates](main/performance.csv)

## Reading the frontier

![Annual return against annualized volatility for the five stocks and long-only portfolios](main/efficient_frontier.png)

The curve starts at the global minimum-variance portfolio. At each higher target return, the code finds the mix with the lowest variance. MSFT sits at the upper end because it has the highest historical mean. The maximum-Sharpe portfolio balances that mean against the other stocks’ volatility and covariance. The 0% annual risk-free rate makes its Sharpe ratio equal to estimated annual return divided by annualized volatility. The rate is a common comparison assumption for this exercise. [Frontier weights and coordinates](main/frontier.csv)

## How much do the weights move?

The code splits the observations into two sets of 65 months and estimates both returns and covariances again within each set.

| Stock | Full sample | Jan 2016–May 2021 | Jun 2021–Oct 2026 |
|---|---:|---:|---:|
| JPM | 10.84% | 8.72% | 5.10% |
| MSFT | 32.86% | 71.23% | 18.73% |
| XOM | 6.33% | 0.00% | 30.07% |
| COST | 24.56% | 20.05% | 22.91% |
| JNJ | 25.40% | 0.00% | 23.19% |

The largest shift was Microsoft’s 52.50-percentage-point decline. Energy moved the other way. The optimizer assigned XOM zero in the first half and 30.07% in the second. The split shows how strongly the answer depends on the period used to estimate the inputs. [Split weights](main/split_weights.csv)

For the bootstrap, each of 500 draws samples 130 months with replacement and fits the maximum-Sharpe portfolio again. Keeping all five stocks together in each sampled month preserves their observed co-movement. Microsoft was the largest holding in the original full sample. Its weight had a **standard deviation of 14.43 percentage points** across the draws. A different set of months can therefore move the weight substantially even with the same investment rules. Drawing months independently also breaks the time sequence, so this check cannot reproduce a prolonged period of volatility clustering. [Bootstrap summary](main/bootstrap_summary.csv)

## How Parts 1 and 2 affect the decision

- **Health care.** JNJ had the lowest observed volatility in Part 1, 18.65% annualized. It earns a substantial place in the candidate portfolio. The 22.70% blend weight also avoids the single-company concentration of the minimum-variance solution.
- **Energy.** Part 1 estimated an XOM variance-shock half-life of about 243 trading days. That estimate was sensitive to extreme observations. XOM’s wide split-sample range gives another reason to moderate the energy weight. The blend assigns 13.17%.
- **Information technology.** Chi estimated a 15.10% annual required return for Microsoft under CAPM and 17.04% under the three-factor model, the largest gap of the five stocks. A manager’s estimate of the compensation needed to hold MSFT depends on the factor model. This uncertainty, together with the 52.50-point swing in the optimized weight, argues for tempering the technology position. Part 3 uses historical monthly means to trace the frontier. Part 2 supplies a separate estimate of the return investors would require. [Chi’s model comparison](../CAPM_v_Fama-French_Returns)

**What would change the choice?** If repeated time splits and later observations produced similar Microsoft and Exxon weights, there would be more reason to give the optimizer greater influence. If the weights continued to swing by tens of percentage points, a larger equal-weight share would reduce dependence on the estimated means. If minimizing volatility became the investment objective, the team could favor the minimum-variance mix after deciding how much single-company exposure it would accept.

## November update

Adding November brings the sample to 131 months. The annual risk-free rate, constraints, bootstrap design and blend rule are the same.

| Measure | Through Oct 2026 | Through Nov 2026 |
|---|---:|---:|
| Max-Sharpe MSFT weight | 32.86% | 30.72% |
| Max-Sharpe COST weight | 24.56% | 28.27% |
| Max-Sharpe XOM weight | 6.33% | 4.34% |
| Max-Sharpe annual return | 19.85% | 19.66% |
| Max-Sharpe annual volatility | 13.85% | 13.84% |
| Max-Sharpe ratio | 1.433 | 1.421 |
| Bootstrap SD of MSFT weight | 14.43 pp | 13.75 pp |
| Blend annual return / volatility | 19.48% / 13.85% | 19.18% / 13.80% |
| Blend Sharpe ratio | 1.407 | 1.390 |

The updated candidate holds JPM **15.51%**, MSFT **25.36%**, XOM **12.17%**, COST **24.13%** and JNJ **22.83%**. Costco gains the most weight. Microsoft remains the largest holding and its bootstrap uncertainty stays well above ten percentage points. The extra month gives little reason to change the blend rule. [November results](november_update/)

## Reproducing the calculations

From the repository root, run `python scripts/04_P3_portfolio.py` for the main sample or `python scripts/04_P3_portfolio.py --update` for the extension. Each command fetches adjusted closes through the same course helper used in Part 1. A standalone copy can also download directly from Yahoo Finance. Each run writes tables and a PNG to the corresponding results directory. The optional `--output` flag saves a run elsewhere. For a saved Part 1 price snapshot, pass `--prices path/to/downloaded_prices.json`.

The published main run uses the saved adjusted prices from the December 1 Part 1 run. The update uses a fresh download through November 30. Small retroactive adjustments to earlier prices are possible. The two [main](main/monthly_returns.csv) and [updated](november_update/monthly_returns.csv) return tables preserve the exact inputs used in each optimization.

For each stock, the monthly simple return is the last adjusted close divided by the previous month’s last adjusted close, minus one. December 2015 provides the price needed for January’s return. The code multiplies monthly arithmetic means and sample covariances by 12. For weights *w*, it calculates portfolio return as *wᵀμ* and volatility as *√(wᵀΣw)*. Each CSV stores weights and returns as decimal fractions. Covariance uses squared decimal-return units. The bootstrap seed is 493.

These figures describe portfolios fitted to historical data. Re-estimating the two halves measures sensitivity to the sample. A prospective performance test would require choosing weights using only earlier data and measuring returns in subsequent months.
