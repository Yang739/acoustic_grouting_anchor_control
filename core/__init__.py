# -*- coding: utf-8 -*-
"""领域核心包标记：只做导出，不写业务逻辑。

依赖：本包内 models / fsm / acoustic / decision / units 五个纯 Python 模块。
作者：寇豆码（Kou，工程师）。
铁律：本包绝不 import hal / comm / data / host / serial / sqlite3 / PySide6。
"""

from .acoustic import AcousticProcessor
from .decision import DecisionEngine
from .fsm import GroutingFSM
from .models import (
    AcousticFeatures,
    AcousticSample,
    Command,
    CommandType,
    DecisionResult,
    FSMEvent,
    GroutingPlan,
    HardwareStatus,
    Judgement,
    RockGrade,
    RuntimeSnapshot,
    SegmentConfig,
    SegmentRecord,
    SegmentStatus,
    SystemState,
    ThresholdConfig,
    utc_now_iso,
)
from .units import KPA_PER_MPA, format_pressure_mpa, kpa_to_mpa, mpa_to_kpa

__all__ = [
    "AcousticFeatures",
    "AcousticProcessor",
    "AcousticSample",
    "Command",
    "CommandType",
    "DecisionEngine",
    "DecisionResult",
    "FSMEvent",
    "format_pressure_mpa",
    "GroutingFSM",
    "GroutingPlan",
    "KPA_PER_MPA",
    "HardwareStatus",
    "Judgement",
    "kpa_to_mpa",
    "mpa_to_kpa",
    "RockGrade",
    "RuntimeSnapshot",
    "SegmentConfig",
    "SegmentRecord",
    "SegmentStatus",
    "SystemState",
    "ThresholdConfig",
    "utc_now_iso",
]
