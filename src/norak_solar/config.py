"""全局配置加载、本地/Colab 路径自动识别、统一 CSV 读写与中文字体配置模块。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def find_project_root(start: Path | None = None) -> Path:
    """自动向上定位包含 config/config.yaml 的项目根目录（兼容本地 uv 与 Google Colab）。"""
    # 1. 若在 Google Colab 环境中运行，优先挂载 Google Drive 并定位仓库目录
    try:
        from google.colab import drive  # type: ignore

        colab_root = Path("/content/drive/MyDrive/norak-lab-solar-forecast")
        if not Path("/content/drive/MyDrive").exists():
            drive.mount("/content/drive")
        if (colab_root / "config" / "config.yaml").exists():
            return colab_root
    except ImportError:
        pass

    # 2. 本地环境：从当前目录逐级向上查找 config/config.yaml
    cur = (start or Path.cwd()).resolve()
    for candidate in [cur, *cur.parents]:
        if (candidate / "config" / "config.yaml").exists():
            return candidate
    raise FileNotFoundError(f"无法从 {cur} 向上定位 config/config.yaml")


def load_config(project_root: Path | None = None) -> tuple[dict[str, Any], Path]:
    """加载 config/config.yaml，返回 (配置字典, 项目根目录 Path)。"""
    root = find_project_root(project_root)
    cfg_path = root / "config" / "config.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg, root


def resolve_paths(cfg: dict[str, Any], project_root: Path) -> dict[str, Path]:
    """将配置文件中的所有相对数据路径统一解析为绝对路径字典。"""
    data_cfg = cfg["data"]
    paths: dict[str, Path] = {
        "root": project_root,
        "raw_dir": project_root / data_cfg["raw_dir"],
        "raw_inverters_dir": project_root / data_cfg["raw_inverters_dir"],
        "raw_weather_path": project_root / data_cfg["raw_weather_path"],
        "raw_sensor_path": project_root / data_cfg["raw_sensor_path"],
        "interim_dir": project_root / data_cfg["interim_dir"],
        "processed_dir": project_root / data_cfg["processed_dir"],
        "external_dir": project_root / data_cfg["external_dir"],
        "figures_dir": project_root / "docs" / "figures",
        "models_dir": project_root / "models",
        "registry_dir": project_root / "models" / "registry",
    }
    # 逐项解析 data/external/ 下的 ECMWF IFS 外部气象存档路径
    for key, rel in data_cfg.get("external_weather", {}).items():
        paths[f"ext_{key}"] = project_root / rel
    return paths


def get_active_stations(cfg: dict[str, Any]) -> list[str]:
    """返回参与当前建模的活跃逆变器名称列表（7 台）。"""
    return [k for k, v in cfg["stations"].items() if v.get("active", True)]


def get_excluded_stations(cfg: dict[str, Any]) -> list[str]:
    """返回暂忽略归档的逆变器名称列表（如停更的停车场北-4号）。"""
    return [k for k, v in cfg["stations"].items() if not v.get("active", True)]


def write_table(df: pd.DataFrame, path: Path, index: bool = False) -> Path:
    """统一保存数据表为 UTF-8 with BOM (.csv)，确保 Excel 与 IDE 直接打开中文无乱码。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        df.to_parquet(path, index=index)
    else:
        df.to_csv(path, encoding="utf-8-sig", index=index)
    return path


def read_table(
    path: Path,
    index_col: str | None = None,
    parse_dates: list[str] | None = None,
) -> pd.DataFrame:
    """统一读取项目数据表（主格式 .csv，兼容 .parquet），自动还原常见时间列类型。

    参数说明：
        path: 文件路径（支持 .csv / .parquet）。
        index_col: 若不为 None，则将该列设为索引（若为时间列会自动转为 DatetimeIndex）。
        parse_dates: 显式指定需解析为 datetime64[ns] 的列名；默认自动检测 timestamp / date 等常见时间列。
    """
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)

    # 自动将标准时间列由字符串还原为 datetime64[ns]
    default_time_cols = ("timestamp", "date", "issue_time", "obs_time", "target_time")
    target_date_cols = parse_dates if parse_dates is not None else [c for c in default_time_cols if c in df.columns]
    for c in target_date_cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])

    if index_col is not None:
        if index_col in df.columns:
            df = df.set_index(index_col)
        if index_col in default_time_cols:
            df.index = pd.to_datetime(df.index)
            df.index.name = index_col
    return df


def setup_chinese_font() -> str | None:
    """自动探测并配置 matplotlib / seaborn 中文字体（兼容 macOS、Linux 与 Google Colab）。"""
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    import seaborn as sns

    candidates = [
        "PingFang SC",
        "Hiragino Sans GB",
        "Heiti SC",
        "STHeiti",
        "Songti SC",
        "Arial Unicode MS",
        "Noto Sans CJK SC",
        "WenQuanYi Zen Hei",
        "SimHei",
        "Microsoft YaHei",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = next((name for name in candidates if name in available), None)
    if chosen is None:
        for fp in [
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        ]:
            if Path(fp).exists():
                fm.fontManager.addfont(fp)
                chosen = fm.FontProperties(fname=fp).get_name()
                break
    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 130
    plt.rcParams["savefig.dpi"] = 160
    sns.set_style(
        "whitegrid",
        {"font.sans-serif": plt.rcParams["font.sans-serif"], "axes.unicode_minus": False},
    )
    return chosen
