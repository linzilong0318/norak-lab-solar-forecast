from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
import re
import pandas as pd


_FILENAME_RE = re.compile(r"^(?P<name>.+?)_(?P<station_id>[0-9a-f]+)_(?P<start>\d{4}-\d{2}-\d{2})_(?P<end>\d{4}-\d{2}-\d{2})\.csv\.gz$")


@dataclass(frozen=True)
class StationFile:
    path: Path
    station_name: str
    station_id: str
    group: str
    start_date: str
    end_date: str


def parse_station_filename(path: Path) -> StationFile:
    match = _FILENAME_RE.match(path.name)
    if match:
        name = match.group("name")
        station_id = match.group("station_id")
        start_date = match.group("start")
        end_date = match.group("end")
    else:
        name = path.stem.replace(".csv", "")
        station_id = "unknown"
        start_date = ""
        end_date = ""

    group = "楼顶" if "楼顶" in name else ("停车场" if "停车场" in name else "其他")
    return StationFile(
        path=path,
        station_name=name,
        station_id=station_id,
        group=group,
        start_date=start_date,
        end_date=end_date,
    )


def list_station_files(raw_dir: str | Path = "data", pattern: str = "*.csv.gz") -> List[StationFile]:
    """Discover all compressed station CSV datasets under raw_dir."""
    base = Path(raw_dir)
    files = sorted(base.glob(pattern))
    return [parse_station_filename(p) for p in files]


def load_station_data(
    file_path: str | Path,
    resample_freq: Optional[str] = "15min",
    timezone: str = "Asia/Shanghai",
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """Load one station .csv.gz file and normalize timestamp and active_power_kw."""
    path = Path(file_path)
    df = pd.read_csv(path, compression="gzip", encoding="utf-8-sig", low_memory=False, nrows=nrows)

    if "日期" not in df.columns:
        raise ValueError(f"Expected '日期' column in {path.name}, got {list(df.columns[:5])}")

    df["timestamp"] = pd.to_datetime(df["日期"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).copy()
    if df["timestamp"].dt.tz is None:
        df["timestamp"] = df["timestamp"].dt.tz_localize(timezone)
    else:
        df["timestamp"] = df["timestamp"].dt.tz_convert(timezone)

    if "有功功率(kW)" in df.columns:
        df["active_power_kw"] = pd.to_numeric(df["有功功率(kW)"], errors="coerce")
    elif "有功功率(W)" in df.columns:
        df["active_power_kw"] = pd.to_numeric(df["有功功率(W)"], errors="coerce") / 1000.0
    else:
        raise ValueError(f"No active power column found in {path.name}")

    if "运行状态" in df.columns:
        df["status"] = df["运行状态"].astype(str)
    elif "逆变器状态" in df.columns:
        df["status"] = df["逆变器状态"].astype(str)

    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
    df = df.set_index("timestamp")

    if resample_freq:
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        agg_df = df[numeric_cols].resample(resample_freq).mean()
        if "status" in df.columns:
            agg_df["status"] = df["status"].resample(resample_freq).first()
        df = agg_df

    return df
