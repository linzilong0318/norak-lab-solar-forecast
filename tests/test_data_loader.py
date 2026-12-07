from pathlib import Path
from src.data.loader import list_station_files, load_station_data
from src.features.solar_features import add_lag_rolling_features, add_time_features
from src.utils.config_parser import load_config


def test_config_and_station_discovery():
    cfg = load_config("config/config.yaml")
    assert cfg["data"]["target_col"] == "active_power_kw"
    stations = list_station_files(cfg["data"]["raw_dir"])
    assert len(stations) == 8


def test_load_sample_and_unit_normalization():
    stations = list_station_files("data")
    by_name = {s.station_name: s for s in stations}

    # 停车场南-1号 uses 有功功率(W) -> converted to kW
    df_p = load_station_data(by_name["停车场南-1号光伏"].path, resample_freq=None, nrows=20)
    assert "active_power_kw" in df_p.columns
    assert df_p["active_power_kw"].max() < 50.0  # converted from W (~7000-12000 W -> 7-12 kW)

    # 楼顶-2号 uses 有功功率(kW)
    df_r2 = load_station_data(by_name["楼顶-2号光伏"].path, resample_freq="15min", nrows=50)
    assert "active_power_kw" in df_r2.columns

    # Feature pipeline smoke test
    feat = add_time_features(df_p[["active_power_kw"]])
    feat = add_lag_rolling_features(feat, lag_steps=(1, 2), rolling_windows=(3,))
    assert "hour_sin" in feat.columns
    assert "active_power_kw_lag_1" in feat.columns
    assert "active_power_kw_roll_mean_3" in feat.columns
