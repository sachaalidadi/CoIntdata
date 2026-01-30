# Kalman Filter Pairs Trading Strategy - Statistical Arbitrage Engine

## Executive Summary
Implementation of a Mean-Reversion strategy using a Kalman filter to dynamically estimate the Hedge Ratio between two cointegrated assets. This approach allows adapting to structural changes in the relationship between the two assets, where a simple OLS regression would fail over the long term.

## Tech Stack
*   **Language**: Python
*   **Data Manipulation**: Pandas, Numpy
*   **Statistical Analysis**: Statsmodels (Cointegration, ADF Test, OLS)
*   **Dynamic Filtering**: PyKalman (State Space Models)
*   **Visualization**: Matplotlib

## Methodology
The strategy relies on the following steps:
1.  **Selection**: Identification of a cointegrated pair of assets (e.g., KO & PEP).
2.  **Modeling**: Use of a Kalman filter to estimate time-varying beta (Hedge Ratio) and alpha (Intercept).
3.  **Signal**: Calculation of the pure Spread (residual) and normalization via a rolling Z-Score.
4.  **Trading**:
    *   Enter Long Spread if Z-Score < -2.0
    *   Enter Short Spread if Z-Score > 2.0
    *   Exit if reversion to mean (|Z-Score| < 0.1) or Stop-Loss.

### Key Visualizations
The project generates charts illustrating:
*   The drifting spread (naive OLS approach) vs the stationary spread (Kalman approach).
*   The dynamic evolution of Beta compared to static Beta.
*   The Z-Score with entry and exit thresholds.

## Results & "Post-Mortem"
Performance analysis over the test period (2019-2024) shows the reality of algorithmic trading:

![Capital Curve](images/CapitalHistory.png)
*(Note: Run the script to generate your own curve)*

*   **Gross Profit**: Positive. The strategy effectively captures mean reversions.
*   **Net Profit (after 3bps costs)**: Neutral/Negative. The impact of slippage and transaction costs would likely have eroded the majority of theoretical gains shown in this simplified backtest.

## Future Improvements
*   **High Frequency Data**: Use intraday data to increase the number of opportunities and reduce overnight holding risk.
*   **Asset Clustering**: Extend pair selection to the entire S&P 500 via clustering techniques (DBSCAN/Optics) to find hidden cointegrations.
*   **Algorithmic Execution**: Implement smart limit orders to reduce slippage, rather than simulated market orders.
