# Your title is:

> **Evaluating StockMixer for Stock Ranking on the Nifty 50 Before, During and After COVID-19: A Comparison with ARIMA and LSTM**

Code for my Master's thesis "Evaluating StockMixer for Stock Ranking on the Nifty 50 Before, During and After COVID-19: A Comparison with ARIMA and LSTM", Saravanan Ganesan, Gisma University of Applied Sciences, 2026.

StockMixer (Fan and Shen, AAAI 2024) is a model that was tested on US stocks. In this project I test it on 41 Indian stocks and compare it with ARIMA and LSTM. I also check whether the results change before, during and after COVID, and whether other market data helps.

## How to run it
1. Open `Nifty50_StockMixer_FINAL.ipynb` in Google Colab and choose a GPU.
2. Press Run all. It can take a few hours. If Colab disconnects, press Run all again and it continues.
3. Then run `Nifty50_Factor_Analysis.ipynb`. It uses the saved results and takes about a minute.
4. For the extra checks and figures, run `python supplementary_checks.py results_final` and `python make_figures.py results_final`.

For a short check, set `QUICK_TEST = True` in the first code cell.

## Files
| File | What it is |
|---|---|
| `Nifty50_StockMixer_FINAL.ipynb` | Step 1: data, models and main results |
| `Nifty50_Factor_Analysis.ipynb` | Step 2: oil, rupee, US markets, RBI rates and major events |
| `supplementary_checks.py` | Correction over all 77 tests, smallest detectable IC, and returns compared with equal weight |
| `make_figures.py` | Figures 4.2, 4.3, 5.1 and 5.2 of the thesis |
| `results_final/` | All tables and graphs |
| `data_collection_log.json` | When and how the data was downloaded |
| `requirements.txt` | Python packages |

## Data
- **Source:** Yahoo Finance, downloaded with the Python package `yfinance`. No account or key is needed.
- **Time:** daily data from October 2013 to 11 December 2026.
- **Stocks:** 41 of the 50 Nifty 50 stocks (list from 30 September 2026). I only use stocks that have prices since October 2013 without a break, for example from a company split. The 9 other stocks and the reasons are in the first code cell.
- **Other market data:** Nifty 50 index, India VIX, Brent oil, USD/INR, S&P 500 and the US 10-year interest rate.
- The raw data is not in this repository. The notebook downloads it.

## Cleaning the data
1. Remove holidays and double dates.
2. Remove stocks with more than 1% missing days, then days where any stock is missing.
3. Fix one mistake in the Yahoo data: the 2026 bonus shares of Trent were only adjusted from 1 January 2026, so I multiply the earlier prices by 2/3.
4. Calculate returns from the adjusted close price, which includes dividends and splits.

## Inputs for the models
- **For each stock:** daily return, change from open to close, gap between high and low, distance from the 5-day average, and trading volume compared with the last 20 days.
- **Other market data** (only in the "+ Macro" models): daily changes, plus the level of India VIX. Foreign data comes out after the Indian market closes, so only values from earlier days are used.

## How the models are tested
- Each neural model learns from 3 years of data. ARIMA is different: it uses the last 120 daily returns of each stock and is fitted again every 5 days. The last 126 days of these decide when training stops.
- The neural models are then tested on the next 6 months. After that, everything moves forward 6 months and repeats, 20 times in total.
- Averages for scaling come from the training data only. Extreme returns are limited to +/-20% in training, but not in the test.
- Every neural model is trained 5 times with different random seeds.

## Scores
- **IC and Rank IC:** how well the predicted order of the stocks matches the real order. Zero means no skill.
- **prec@10:** how many of the 10 chosen stocks went up.
- **Sharpe ratio:** return compared with risk, after trading costs.
- **Significance:** Newey-West t-tests with Holm correction.

## Result files
| File | Content |
|---|---|
| `table0_*.csv`, `fig0_volatility.png` | Volatility in the three periods |
| `table1_models.csv` | Comparison of the models |
| `table2_ablations.csv` | StockMixer with one part removed |
| `table3_significance.csv` | Significance tests |
| `table4_covid_years.csv` | 2020 and 2021-2022 separately |
| `fig1_portfolios.png`, `fig2_ic_by_year.png` | Portfolio growth, and IC for each year |
| `factors/` | Tables 5 to 8 and Figure 3 on the other market factors |
| `daily_values.csv` | Daily IC and returns |
| `all_metrics.csv` | All scores |
| `folds.csv` | Exact training and test dates |
| `hyperparameters.csv`, `settings.json` | Model settings and package versions |

## Differences from the original StockMixer
The model was rebuilt for this project. It is not the authors' code, which is at https://github.com/SJTU-Quant/StockMixer. The inputs, the number of stocks and the scaling are also different.

## Limits
- The stocks are from today's index, so companies that dropped out are missing (survivorship bias).
- 41 stocks is a small group compared with the original paper.
- Yahoo Finance is not an official exchange source.
- Foreign and domestic investor flows (FII/DII) are not included.
- The model settings were not tuned.
