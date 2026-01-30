import pandas as pd
from src.data_loader import load_data
from src.analysis import (
    check_cointegration, 
    calculate_ols_beta, 
    calculate_spread, 
    check_stationarity,
    run_kalman_filter,
    calculate_z_score
)
from src.backtest import apply_strategy
from src.plotting import (
    plot_normalized_prices,
    plot_spread_static,
    plot_kalman_beta,
    plot_spread_kalman,
    plot_z_score,
    plot_capital_history
)

def main():
    # --- Configuration ---
    TICKERS = ["KO", "PEP"]
    START_DATE = "2019-01-01"
    END_DATE = "2024-01-01"
    
    # 1. Load Data
    print(f"\n--- Loading Data for {TICKERS} ---")
    data = load_data(TICKERS, START_DATE, END_DATE)
    print("Head of data:")
    print(data.head())
    
    plot_normalized_prices(data, title=f"Normalized Evolution {TICKERS[0]} vs {TICKERS[1]} (Adjusted)")
    
    # 2. Cointegration Test
    print(f"\n--- Cointegration Test ---")
    score, pvalue, is_coint = check_cointegration(data[TICKERS[0]], data[TICKERS[1]])
    print(f"T-score: {score:.4f}")
    print(f"P-value: {pvalue:.4f}")
    if is_coint:
        print("Result: The two stocks are cointegrated (p < 0.05).")
    else:
        print("Result: The two stocks are NOT cointegrated (p >= 0.05). Proceeding anyway for demonstration.")

    # 3. Static Analysis (OLS)
    print(f"\n--- Static OLS Analysis ---")
    beta_static = calculate_ols_beta(data[TICKERS[0]], data[TICKERS[1]])
    print(f"Static Hedge Ratio (Beta): {beta_static:.4f}")
    
    spread_static = calculate_spread(data[TICKERS[0]], data[TICKERS[1]], beta_static)
    plot_spread_static(spread_static, spread_static.mean(), beta_static)
    
    # Check stationarity of static spread
    adf_stat, adf_p, _ = check_stationarity(spread_static)
    print(f"Static Spread ADF P-value: {adf_p:.4f}")

    # 4. Dynamic Analysis (Kalman Filter)
    print(f"\n--- Dynamic Kalman Filter Analysis ---")
    # We watch KO (y) and use PEP (x)
    state_means, state_covs, dynamic_beta, dynamic_alpha = run_kalman_filter(data[TICKERS[0]], data[TICKERS[1]])
    
    plot_kalman_beta(data.index, dynamic_beta, beta_static)
    
    # Calculate pure spread (epsilon)
    # Spread = y - (beta * x + alpha)
    spread_kalman = data[TICKERS[0]] - (data[TICKERS[1]] * dynamic_beta + dynamic_alpha)
    plot_spread_kalman(spread_kalman, title="Pure Kalman Spread (Centered)")

    # 5. Signal Generation (Z-Score)
    print(f"\n--- Generating Z-Score ---")
    z_score = calculate_z_score(spread_kalman, window=30)
    plot_z_score(z_score)
    
    # 6. Backtesting
    print(f"\n--- Running Backtest ---")
    dates, capital_history = apply_strategy(
        z_score.values, 
        data, 
        dynamic_beta, 
        threshold=2.0, 
        stop_loss_z=3.5, 
        vix_strategy=False
    )
    
    plot_capital_history(dates, capital_history)
    
    # 7. Performance Metrics
    df_capital = pd.DataFrame({'Date': dates, 'Capital': capital_history})
    df_capital.set_index('Date', inplace=True)
    
    if not df_capital.empty:
        df_capital['Returns'] = df_capital['Capital'].pct_change()
        # Simple annualization
        annual_perf = df_capital['Returns'].resample('Y').sum() * 100
        
        print("\n--- Annual Performance (%) ---")
        print(annual_perf)
        
        cumulative_return = (df_capital['Capital'].iloc[-1] - df_capital['Capital'].iloc[0]) / df_capital['Capital'].iloc[0] * 100
        print(f"\nCumulative Return: {cumulative_return:.2f}%")
        
        print(f"Mean Annual Return: {annual_perf.mean():.2f}%")
    else:
        print("No trades were made.")

if __name__ == "__main__":
    main()