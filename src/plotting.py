import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def plot_normalized_prices(data: pd.DataFrame, title: str = "Normalized Price Evolution") -> None:
    """Plot prices normalized to start at 100."""
    norm_data = data / data.iloc[0] * 100
    norm_data.plot(figsize=(12, 6))
    plt.title(title)
    plt.show()

def plot_spread_static(spread: pd.Series, mean: float, beta: float, title: str = None) -> None:
    """Plot the spread from static OLS."""
    if title is None:
        title = f"Spread History (KO - {beta:.2f} * PEP)"
    
    plt.figure(figsize=(12, 6))
    spread.plot()
    plt.axhline(mean, color='red', linestyle='--')
    plt.title(title)
    plt.legend(['Spread', 'Mean'])
    plt.show()

def plot_kalman_beta(dates: pd.Index, dynamic_beta: np.ndarray, static_beta: float) -> None:
    """Compare Dynamic Kalman Beta vs Static OLS Beta."""
    plt.figure(figsize=(12, 6))
    plt.plot(dates, dynamic_beta, label='Kalman Beta (Dynamic)')
    plt.axhline(static_beta, color='red', linestyle='--', label=f'OLS Beta (Fixed: {static_beta:.3f})')
    plt.title("Evolution of KO/PEP Relationship: Dynamic Beta vs Fixed Beta")
    plt.legend()
    plt.show()

def plot_spread_kalman(spread: pd.Series, title: str = "Kalman-Optimized Spread") -> None:
    """Plot the spread derived from Kalman filter."""
    plt.figure(figsize=(12, 6))
    spread.plot()
    plt.title(title)
    plt.axhline(0, color='red', linestyle='--')
    plt.show()

def plot_z_score(z_score: pd.Series, threshold: float = 2.0) -> None:
    """Plot Z-Score with trading thresholds."""
    plt.figure(figsize=(12, 6))
    z_score.plot(label='Z-Score')
    plt.axhline(threshold, color='green', linestyle='--', label='Sell Threshold (Short)')
    plt.axhline(-threshold, color='red', linestyle='--', label='Buy Threshold (Long)')
    plt.axhline(0, color='black', linewidth=0.5)
    plt.legend()
    plt.title("Final Trading Signal: Kalman Z-Score")
    plt.show()

def plot_capital_history(dates: list, capital_history: list) -> None:
    """Plot the evolution of capital over time."""
    plt.figure(figsize=(12, 6))
    plt.plot(dates, capital_history)
    plt.title("Capital History from Trading Strategy")
    plt.xlabel("Date")
    plt.ylabel("Capital ($)")
    plt.show()
