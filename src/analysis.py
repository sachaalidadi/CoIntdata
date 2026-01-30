import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint, adfuller
from pykalman import KalmanFilter

def check_cointegration(series1: pd.Series, series2: pd.Series) -> tuple[float, float, bool]:
    """
    Perform the Engle-Granger cointegration test.
    
    Returns:
        score: The t-statistic of the test.
        pvalue: The p-value of the test.
        is_coint: Boolean indicating if pvalue < 0.05.
    """
    score, pvalue, _ = coint(series1, series2)
    is_coint = pvalue < 0.05
    return score, pvalue, is_coint

def calculate_ols_beta(y: pd.Series, x: pd.Series) -> float:
    """
    Calculate the static hedge ratio (beta) using OLS.
    y = beta * x + alpha
    """
    X = sm.add_constant(x)
    model = sm.OLS(y, X).fit()
    return model.params.iloc[1] # Assumes x is the second column after constant

def calculate_spread(y: pd.Series, x: pd.Series, beta: float) -> pd.Series:
    """Calculate the spread: y - beta * x"""
    return y - beta * x

def check_stationarity(timeseries: pd.Series) -> tuple[float, float, dict]:
    """
    Perform Augmented Dickey-Fuller test.
    """
    result = adfuller(timeseries)
    return result[0], result[1], result[4]

def run_kalman_filter(y: pd.Series, x: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run Kalman Filter to estimate dynamic regression coefficients (alpha, beta).
    Model: y = alpha + beta * x + noise
    
    Returns:
        state_means: The filtered state means (beta, alpha)
        state_covs: The filtered state covariances
        dynamic_beta: Extracted beta series
        dynamic_alpha: Extracted alpha series
    """
    # 1. Data Preparation
    # We watch y (KO) and use x (PEP) as explanatory variable
    # State vector is [Beta, Alpha] (or [PEP coefficient, Intercept])
    # Observation equation: y_t = [x_t, 1] * [Beta_t, Alpha_t]^T + v_t
    
    # Form [x, 1] for each time step
    obs_mat = sm.add_constant(x.values)[:, [1, 0]] # [x, 1]
    
    trans_cov = 1e-5 / (1 - 1e-5) * np.eye(2) # "Noise" parameter (transition covariance)
    
    # 2. Filter Initialization
    kf = KalmanFilter(
        n_dim_obs=1, 
        n_dim_state=2,
        initial_state_mean=np.zeros(2),
        initial_state_covariance=np.ones((2, 2)),
        transition_matrices=np.eye(2),
        observation_matrices=obs_mat[:, np.newaxis, :],
        observation_covariance=1.0, # Assumed observation noise
        transition_covariance=trans_cov
    )
    
    # 3. Running the filter
    state_means, state_covs = kf.filter(y.values)
    
    # 4. Extracting
    dynamic_beta = state_means[:, 0]
    dynamic_alpha = state_means[:, 1]
    
    return state_means, state_covs, dynamic_beta, dynamic_alpha

def calculate_z_score(spread: pd.Series, window: int = 30) -> pd.Series:
    """Calculate the rolling z-score of the spread."""
    rolling_mean = spread.rolling(window=window).mean()
    rolling_std = spread.rolling(window=window).std()
    z_score = (spread - rolling_mean) / rolling_std
    # Note: original code used spread / rolling_std directly for 'z_score' calculation on the 'pure spread'
    # The 'pure spread' (epsilon) from Kalman is already 'centered' conceptually around 0 in the long run,
    # but strictly speaking z-score standardizes it.
    # The original code did: z_score = spread_pur / rolling_std (without subtracting mean).
    # Since spread_pur corresponds to the residual, its mean is assumed 0.
    # We will stick to the original logic: z = spread / std
    return spread / rolling_std
