"""Pure time series forecasting functions for violation count prediction.

Contains zero I/O operations and zero side effects.  Accepts a weekly
pandas Series and returns a forecast DataFrame.  All model parameters are
explicit arguments — no config reads.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def exponential_smoothing_forecast(
    series: pd.Series,
    periods: int = 4,
    confidence_level: float = 0.95,
) -> pd.DataFrame:
    """Forecast a weekly time series using Holt-Winters Exponential Smoothing.

    Fits an additive trend Exponential Smoothing model (no seasonal component)
    on ``series`` and extrapolates ``periods`` steps ahead.  Confidence
    intervals are estimated from the standard deviation of historical
    residuals.

    Args:
        series: Weekly aggregated violation counts with a ``DatetimeIndex``
            where each entry corresponds to a Monday week-start.  Must
            contain at least 2 observations for the model to fit.
        periods: Number of future weekly periods to forecast ahead.
        confidence_level: Confidence interval level in (0, 1).  For example,
            ``0.95`` produces ±1.96σ intervals.

    Returns:
        DataFrame with ``periods`` rows and four columns:

    Schema:
        week_start (datetime): ISO week start date (Monday) for each
            forecast horizon.
        forecast (float): Predicted violation count, clipped to ≥ 0.
        lower (float): Lower confidence bound, clipped to ≥ 0.
        upper (float): Upper confidence bound.
    """
    if len(series) < 2:
        raise ValueError(
            f"Series must have at least 2 observations; got {len(series)}."
        )

    model = ExponentialSmoothing(
        series.values,
        trend="add",
        damped_trend=True,
        seasonal=None,
        initialization_method="estimated",
    )
    fit = model.fit(optimized=True)

    forecast_values = fit.forecast(periods)
    residuals_std = float(np.std(fit.resid))
    z = float(norm.ppf((1.0 + confidence_level) / 2.0))

    last_date = series.index[-1]
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(weeks=1),
        periods=periods,
        freq="W-MON",
    )

    return pd.DataFrame({
        "week_start": future_dates,
        "forecast": forecast_values.clip(min=0),
        "lower": (forecast_values - z * residuals_std).clip(min=0),
        "upper": forecast_values + z * residuals_std,
    })
