# -*- coding: utf-8 -*-
"""模块职责：加载并查询 `config/standard_table.json`（四级注浆标准表单一事实来源）。

依赖：仅标准库（json / copy / logging / pathlib）与同包 settings 的路径常量。
作者：寇豆码（Kou，工程师）。
关键约定：
    1. 本模块负责文件 IO 与查询/展示，领域核心层只接收普通 dict，不反向依赖配置层；
    2. 文件缺失或损坏时回退"空壳兜底表"，保证任何环境都能打印/查询而不阻断闭环；
    3. criteria 为软件占位阈值，真机数据到位后改标准表或 grading.criteria 即可标定。
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from .settings import PROJECT_ROOT

logger = logging.getLogger(__name__)

# 默认标准表路径（相对项目根）
DEFAULT_STANDARD_TABLE_PATH: str = "config/standard_table.json"

# 兜底判据：仅用于标准表文件不可读时维持接口可用，数值与 standard_table.json 一致
DEFAULT_CRITERIA: Dict[str, float] = {
    "velocity_intact_min": 2000.0,
    "attenuation_intact_max": 0.4,
    "velocity_slight_min": 1900.0,
    "attenuation_slight_max": 0.6,
    "velocity_fracture_max": 1700.0,
    "attenuation_severe_min": 1.2,
}

# grade_table 的键顺序：完整 → 轻微 → 破碎 → 严重破碎 → 特征不足
_GRADE_KEYS = ("STABLE", "SLIGHT", "FRACTURE", "LOOSE", "UNKNOWN")

# 未注入/未知等级时的空条目，字段与标准表逐项对齐
_EMPTY_ENTRY: Dict[str, Any] = {
    "business_grade": "",
    "acoustic_signature": "",
    "judgement": "",
    "grouting_position": "",
    "pressure_range_mpa": {"min": 0.0, "max": 0.0, "label": ""},
    "grout": "",
    "control_note": "",
    "need_more": False,
}


def _build_fallback_table() -> Dict[str, Any]:
    """用途：构造"空壳兜底表"——五个等级键齐全但内容为空，保证查询接口不抛异常。"""
    grade_table: Dict[str, Any] = {}
    for key in _GRADE_KEYS:
        entry = copy.deepcopy(_EMPTY_ENTRY)
        entry["business_grade"] = key
        grade_table[key] = entry
    return {
        "version": "fallback",
        "grade_table": grade_table,
        "criteria": dict(DEFAULT_CRITERIA),
    }


class StandardTable:
    """标准表查询对象：持有 grade_table 与 criteria，提供查询与人类可读打印。"""

    def __init__(self, data: Optional[Dict[str, Any]] = None) -> None:
        """用途：用 JSON 解析结果构造对象；非字典或缺键时逐项回退，绝不抛异常。"""
        source: Dict[str, Any] = data if isinstance(data, dict) else {}
        raw_grades = source.get("grade_table")
        raw_criteria = source.get("criteria")
        self.data: Dict[str, Any] = {
            "version": str(source.get("version", "")),
            "grade_table": copy.deepcopy(raw_grades) if isinstance(raw_grades, dict) else {},
            "criteria": copy.deepcopy(raw_criteria) if isinstance(raw_criteria, dict) else dict(DEFAULT_CRITERIA),
        }

    @property
    def grade_table(self) -> Dict[str, Any]:
        """用途：返回等级 → 标准条目的原始字典（供 controller 注入 DecisionEngine）。"""
        return self.data["grade_table"]

    @property
    def criteria(self) -> Dict[str, Any]:
        """用途：返回 standard 模式四级判据阈值字典。"""
        return self.data["criteria"]

    def standard_of(self, grade: Any) -> Dict[str, Any]:
        """用途：按 RockGrade 或其字符串值查询标准条目，未知等级返回空条目（不抛异常）。"""
        key = grade.value if hasattr(grade, "value") else str(grade)
        entry = self.grade_table.get(key)
        if isinstance(entry, dict):
            return entry
        return copy.deepcopy(_EMPTY_ENTRY)

    def format_table(self) -> str:
        """用途：生成人类可读的四级标准表文本，供 CLI `--show-standard` 打印。"""
        lines: list[str] = ["四级注浆标准表：", "=" * 72]
        for key in _GRADE_KEYS:
            entry = self.grade_table.get(key)
            if not isinstance(entry, dict):
                continue
            raw_pressure = entry.get("pressure_range_mpa")
            if isinstance(raw_pressure, dict):
                pressure_label = str(raw_pressure.get("label", ""))
            else:
                pressure_label = str(raw_pressure or "")
            lines.append(
                f"[{key}] {entry.get('business_grade', '')}｜声波：{entry.get('acoustic_signature', '')}"
            )
            lines.append(
                f"    判识：{entry.get('judgement', '')}；注浆位置：{entry.get('grouting_position', '')}"
            )
            lines.append(f"    压力：{pressure_label}；浆液：{entry.get('grout', '')}")
            lines.append(f"    控制：{entry.get('control_note', '')}")
        lines.append("-" * 72)
        criteria_text = "，".join(f"{key}={value}" for key, value in self.criteria.items())
        lines.append(f"判据阈值（软件占位，待试验台标定）：{criteria_text}")
        lines.append("=" * 72)
        return "\n".join(lines)


def load_standard_table(path: Optional[str] = None) -> StandardTable:
    """用途：读取标准表 JSON；相对路径按项目根解析，文件缺失/损坏时回退空壳兜底表。"""
    candidate = str(path) if path else DEFAULT_STANDARD_TABLE_PATH
    resolved = Path(candidate).expanduser()
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    try:
        with resolved.open("r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if not isinstance(loaded, dict):
            raise ValueError("标准表顶层不是对象")
        logger.info("标准表已加载：%s", resolved)
        return StandardTable(loaded)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        logger.warning("读取标准表失败（使用空壳兜底表）：%s -> %s", resolved, exc)
        return StandardTable(_build_fallback_table())


__all__ = ["StandardTable", "load_standard_table", "DEFAULT_STANDARD_TABLE_PATH"]
