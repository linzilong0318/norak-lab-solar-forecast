"""norak_solar：诺雅克实验中心 15 分钟滚动光伏功率预测（24h 短期 + 4h 超短期）核心库。

设计原则：
1. 离线清洗、多阶段消融实验与未来线上推理共用同一套核心实现，避免口径漂移；
2. 全部数据表格统一采用 UTF-8 with BOM (.csv) 存储，便于直接查看与跨平台复用。
"""

from .config import (
    find_project_root,
    get_active_stations,
    get_excluded_stations,
    load_config,
    read_table,
    resolve_paths,
    setup_chinese_font,
    write_table,
)

__all__ = [
    "find_project_root",
    "get_active_stations",
    "get_excluded_stations",
    "load_config",
    "read_table",
    "resolve_paths",
    "setup_chinese_font",
    "write_table",
]
