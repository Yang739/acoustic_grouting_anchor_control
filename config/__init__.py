# -*- coding: utf-8 -*-
"""配置包：只做导出，不写业务逻辑。

作者：寇豆码（Kou，工程师）。
对外暴露 load_config（深合并配置加载器）、DEFAULT_CONFIG（默认配置单一来源）
与 load_standard_table / StandardTable（四级注浆标准表查询入口）。
"""

from .standard_table import DEFAULT_STANDARD_TABLE_PATH, StandardTable, load_standard_table
from .settings import (
    CONFIG_ENV_VAR,
    DEFAULT_CONFIG,
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    deep_merge,
    load_config,
    resolve_config_path,
    resolve_path,
)

__all__ = [
    "CONFIG_ENV_VAR",
    "DEFAULT_CONFIG",
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_STANDARD_TABLE_PATH",
    "PROJECT_ROOT",
    "StandardTable",
    "deep_merge",
    "load_config",
    "load_standard_table",
    "resolve_config_path",
    "resolve_path",
]
