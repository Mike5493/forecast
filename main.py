# ===================================================================================
# Sales Forecasting with Linear Regression
# The only external dependency is numpy, and is designed to run in a standard Python 3 environment.
# Colorful console output is used for better readability.
# ************************************************************************************
# This script generates synthetic monthly sales data, fits a linear regression model
# with trend and seasonality components, evaluates the model using rolling window validation,
# and forecasts sales for the next 6 months.
# ************************************************************************************
# Author: Mike5493
# Date: 2026-01-07
# ====================================================================================


from typing import Tuple

import numpy as np

class Ansi:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"

    RED     = "\033[31m"
    GREEN   = "\033[32m"
    YELLOW  = "\033[33m"
    BLUE    = "\033[34m"
    CYAN    = "\033[36m"
    GRAY    = "\033[90m"


def print_header(title: str) -> None:
    line = "=" * len(title)
    print(f"\n{Ansi.BOLD}{Ansi.CYAN}{title}{Ansi.RESET}")
    print(f"{Ansi.CYAN}{line}{Ansi.RESET}")


def print_kv(label: str, value: str) -> None:
    print(
        f"{Ansi.GRAY}{label:<25}{Ansi.RESET} : "
        f"{Ansi.BOLD}{value}{Ansi.RESET}"
    )

def print_rolling_stats(errors: np.ndarray) -> None:
    print_header("Rolling Window Evaluation")

    print_kv("Window Count", f"{len(errors)}")
    print_kv("Mean MSE",     f"{Ansi.GREEN}{errors.mean():5.2f}{Ansi.RESET}")
    print_kv("Std Dev",      f"{Ansi.YELLOW}{errors.std():5.2f}{Ansi.RESET}")
    print_kv("Min MSE",      f"{errors.min():4.2f}")
    print_kv("Max MSE",      f"{errors.max():5.2f}")

def print_forecast(
        forecast:    np.ndarray,
        start_month: int
) -> None:
    
    print_header("6-Month Forecast")

    print(
        f"{Ansi.BLUE}{'Month':>6}{Ansi.RESET} | "
        f"{Ansi.BLUE}{'Forecasted Sales':>18}{Ansi.RESET}"
    )
    print(f"{Ansi.GRAY}{"-" * 28}{Ansi.RESET}")

    for i, value in enumerate(forecast):
        month = start_month + i
        print(
            f"{Ansi.GRAY}{month:6d}{Ansi.RESET} | "
            f"{Ansi.GREEN}{value:18.2f}{Ansi.RESET}"
        )


def generate_synthetic_data() -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        t     : shape (N,)
        sales : shape (N,)
    """
    N = 24  # months
    rng = np.random.default_rng(42)

    t = np.arange(N)

    sales = (
        100
        + 2.0 * t                            # trend
        + 20.0 * np.sin(2 * np.pi * t / 12)  # seasonality
        + rng.normal(0, 5, size=N)           # noise
    )

    return t, sales


def build_features(t: np.ndarray) -> np.ndarray:
    """
    Desgin matrix X

    Columns:
    - bias (1)
    - trend (t)
    - sin(month)
    - cos(month)

    Shape: (N, 4)
    """
    t = t.astype(float)

    X = np.column_stack(
        [
            np.ones_like(t),             # bias
            t,                           # trend
            np.sin(2 * np.pi * t / 12),  # sin(month)
            np.cos(2 * np.pi * t / 12),  # cos(month)
        ]
    )

    return X


def fit_linear_regression(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Returns:
        beta : shape (D,)
    """
    XtX = X.T @ X
    Xty = X.T @ y
    beta = np.linalg.solve(XtX, Xty)
    return beta


def predict(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return X @ beta


def rolling_window_mse(
    t: np.ndarray,
    y: np.ndarray,
    train_window: int,
) -> np.ndarray:
    errors: list[float] = []

    for start in range(len(t) - train_window - 1):
        end = start + train_window

        t_train = t[start:end]
        y_train = y[start:end]

        t_test = t[end : end + 1]
        y_test = y[end : end + 1]

        X_train = build_features(t_train)
        x_test = build_features(t_test)

        beta = fit_linear_regression(X_train, y_train)
        y_pred = predict(x_test, beta)

        mse = np.mean((y_test - y_pred) ** 2)
        errors.append(float(mse))

    return np.array(errors)


def train_final_model(
    t: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    X = build_features(t)
    beta = fit_linear_regression(X, y)
    return beta


def forecast(beta: np.ndarray, t_start: int, num_months: int) -> np.ndarray:
    t_future = np.arange(t_start, t_start + num_months)
    X_future = build_features(t_future)
    return predict(X_future, beta)


def main():
    t, sales = generate_synthetic_data()

    # Rolling validation
    errors = rolling_window_mse(t, sales, train_window=12)
    print_rolling_stats(errors)

    # Train final model
    beta = train_final_model(t, sales)

    # Forecast next 6 months
    future_sales = forecast(beta, t_start=len(t), num_months=6)
    print_forecast(future_sales, start_month=len(t))

if __name__ == "__main__":
    main()
