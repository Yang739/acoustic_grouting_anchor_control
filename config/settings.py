# -*- coding: utf-8 -*-
"""模块职责：读取并合并 `settings.json`，提供默认值填充与路径解析。

依赖：仅标准库（json / os / pathlib / copy / logging）。
作者：寇豆码（Kou，工程师）。
关键约定：
    1. 配置文件是唯一配置源，学生只改需要的键，其余键由 DEFAULT_CONFIG 深合并补全；
    2. 环境变量 ACOUSTIC_CONFIG 可覆盖默认配置路径，便于测试注入临时配置；
    3. 相对路径（数据库、日志）统一相对项目根目录解析。
"""

from __future__ import annotations

import copy
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# 项目根目录：config/settings.py 的上一级目录
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# 默认配置路径（相对项目根目录）
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config" / "settings.json"

# 覆盖配置路径的环境变量名
CONFIG_ENV_VAR: str = "ACOUSTIC_CONFIG"

# 全部默认配置：与 config/settings.json 保持一致，用于深合并补全缺字段
DEFAULT_CONFIG: Dict[str, Any] = {
    "hardware": {
        "backend": "simulated",
        "serial": {"port": "COM3", "baudrate": 115200, "timeout_s": 1.0},
        "tcp": {
            "host": "127.0.0.1",
            "port": 5000,
            "timeout_s": 2.0,
            "heartbeat_s": 5.0,
        },
    },
    # 对外/配置/展示用 MPa，内部字段恒为 kPa；默认 0.4 MPa 等价于原 400 kPa 上限（R1）
    "pressure": {"unit": "MPa", "max_pressure_mpa": 0.4, "display_unit": "MPa"},
    # 默认 legacy 保持老三分类；切到 standard 启用四级判识（R2）
    "grading": {
        "grade_scheme": "legacy",
        "standard_table_path": "config/standard_table.json",
        "criteria": {},  # 留空则使用 standard_table.json 的 criteria，可在此覆盖标定值
    },
    "simulation": {
        "seed": 42,
        "sample_rate_hz": 10000,
        "fill_seconds": 6.0,
        "base_velocity_m_s": 1800.0,
        "noise_amplitude": 0.05,
    },
    "acoustic": {
        "wavelet": "db4",
        "denoise_level": 3,
        "threshold": {
            "rms_gain_db_min": 1.5,
            "velocity_gain_pct_min": 5.0,
            "attenuation_drop_pct_min": 10.0,
            "min_rules_passed": 2,
            "consecutive_pass_count": 3,
            "max_grout_seconds": 30.0,
            "max_pressure_kpa": 400.0,
        },
    },
    "plan": {
        "strategy": "由深及浅·先微后宏",
        "segments": [
            {
                "segment_id": 1,
                "depth_mm": 300,
                "valve_id": 1,
                "target_pressure_kpa": 180,
                "grout_type": "细水泥",
                "enabled": True,
            },
            {
                "segment_id": 2,
                "depth_mm": 200,
                "valve_id": 2,
                "target_pressure_kpa": 220,
                "grout_type": "细水泥",
                "enabled": True,
            },
            {
                "segment_id": 3,
                "depth_mm": 100,
                "valve_id": 3,
                "target_pressure_kpa": 260,
                "grout_type": "普通水泥",
                "enabled": True,
            },
        ],
    },
    "database": {"path": "data/grouting.db", "echo_sql": False},
    "logging": {"level": "INFO", "file": "logs/run.log"},
}


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """用途：递归合并两个字典，override 中的键覆盖 base，嵌套字典逐层合并。"""
    merged: Dict[str, Any] = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def resolve_config_path(path: Optional[str] = None) -> Path:
    """用途：确定配置文件路径：显式参数 > 环境变量 > 默认路径。"""
    candidate: str = "" if path is None else str(path)
    if not candidate:
        candidate = os.environ.get(CONFIG_ENV_VAR, "")
    if not candidate:
        return DEFAULT_CONFIG_PATH
    resolved = Path(candidate).expanduser()
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    return resolved


def resolve_path(path: str) -> str:
    """用途：把配置中的相对路径解析为相对项目根目录的绝对路径字符串。"""
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    return str(resolved.resolve())


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """用途：加载配置并用默认值深合并补全，文件缺失或损坏时回退到默认配置。"""
    config_path = resolve_config_path(path)
    override: Dict[str, Any] = {}
    if config_path.is_file():
        try:
            with config_path.open("r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            if isinstance(loaded, dict):
                override = loaded
            else:
                logger.warning("配置文件顶层不是对象，已忽略：%s", config_path)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("读取配置失败（将使用默认值）：%s -> %s", config_path, exc)
    else:
        logger.warning("配置文件不存在（将使用默认值）：%s", config_path)
    config = deep_merge(DEFAULT_CONFIG, override)
    # 数据库与日志路径统一转成绝对路径，避免不同工作目录下落库位置漂移
    config["database"]["path"] = resolve_path(str(config["database"]["path"]))
    config["logging"]["file"] = resolve_path(str(config["logging"]["file"]))
    return config


__all__ = [
    "CONFIG_ENV_VAR",
    "DEFAULT_CONFIG",
    "DEFAULT_CONFIG_PATH",
    "PROJECT_ROOT",
    "deep_merge",
    "load_config",
    "resolve_config_path",
    "resolve_path",
]
