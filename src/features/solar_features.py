from typing import Iterable, Optional
import numpy as np
import pandas as pd


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical calendar and time-of-day features from DatetimeIndex."""
    out = df.copy()
    idx = out.index
    hour_float = idx.hour + idx.minute / 60.0
    doy = idx.day_of_year

    out["hour"] = idx.hour
    out["minute"] = idx.minute
    out["dayofyear"] = doy
    out["month"] = idx.month
    out["dayofweek"] = idx.day_of_week

    out["hour_sin"] = np.sin(2.0 * np.pi * hour_float / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour_float / 24.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    return out


def add_lag_rolling_features(
    df: pd.DataFrame,
    target_col: str = "active_power_kw",
    lag_steps: Iterable[int] = (1, 2, 4, 8, 96, 192),
    rolling_windows: Iterable[int] = (4, 12, 24),
) -> pd.DataFrame:
    """Add causal lag and rolling statistics (shifted by 1 step to prevent leakage)."""
    out = df.copy()
    series = out[target_col]
    for step in lag_steps:
        out[f"{target_col}_lag_{step}"] = series.shift(step)

    shifted = series.shift(1)
    for win in rolling_windows:
        out[f"{target_col}_roll_mean_{win}"] = shifted.rolling(window=win, min_periods=1).mean()
        out[f"{target_col}_roll_std_{win}"] = shifted.rolling(window=win, min_periods=1).std().fillna(0.0)
    return out


def add_solar_geometry_features(
    df: pd.DataFrame,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
) -> pd.DataFrame:
    """Optionally compute solar zenith, azimuth, and clear-sky GHI via pvlib."""
    if latitude is None or longitude is None:
        return df.copy()

    import pvlib

    out = df.copy()
    site = pvlib.location.Location(latitude=latitude, longitude=longitude, tz=out.index.tz)
    solpos = site.get_solarposition(out.index)
    clearsky = site.get_clearsky(out.index)

    out["solar_zenith"] = solpos["apparent_zenith"].values
    out["solar_elevation"] = solpos["apparent_elevation"].values
    out["solar_azimuth"] = solpos["azimuth"].values
    out["clearsky_ghi"] = clearsky["ghi"].values
    return out
