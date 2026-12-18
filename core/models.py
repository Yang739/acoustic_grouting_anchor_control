# -*- coding: utf-8 -*-
"""模块职责：定义全系统唯一的枚举与数据契约（11 状态 / 10 事件 / 7 指令及全部数据类）。

依赖：仅标准库（enum / dataclasses / datetime / typing）。
作者：寇豆码（Kou，工程师）。
关键约定：
    1. 本文件是数据契约的单一来源，任何层不得另起炉灶定义同义枚举或数据类；
    2. 所有时间戳统一用 ISO 8601 UTC 字符串（utc_now_iso）；
    3. 所有字段均给默认值，便于学生用关键字参数构造与单测；
    4. 本模块绝不 import HAL / comm / data / host / serial / sqlite3。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    """用途：返回当前 UTC 时间的 ISO 8601 字符串，全系统时间戳唯一格式。"""
    return datetime.now(timezone.utc).isoformat()


class SystemState(str, Enum):
    """系统状态枚举：闭环的 11 个稳定/过渡状态。"""

    IDLE = "IDLE"                  # 待机：初始化或 RESET 后
    PRE_SCAN = "PRE_SCAN"          # 声波预扫描
    IDENTIFY = "IDENTIFY"          # 判识并制定注浆策略
    ALIGN = "ALIGN"                # 电机毫米级对位
    GROUTING = "GROUTING"          # 注浆执行
    DETECTING = "DETECTING"        # 实时声波检测
    JUDGING = "JUDGING"            # 达标判定
    SWITCHING = "SWITCHING"        # 达标后切换下一段
    COMPLETED = "COMPLETED"        # 全部完成
    FAULT = "FAULT"                # 故障（超时/超压/硬件异常）
    MANUAL = "MANUAL"              # 人工接管


class FSMEvent(str, Enum):
    """状态机事件枚举：驱动状态迁移的 10 种正式事件。"""

    START = "START"
    SCAN_DONE = "SCAN_DONE"
    FEATURES_READY = "FEATURES_READY"
    ALIGNED = "ALIGNED"
    GROUT_TICK = "GROUT_TICK"
    JUDGEMENT = "JUDGEMENT"
    TIMEOUT = "TIMEOUT"
    STOP = "STOP"
    MANUAL_OVERRIDE = "MANUAL_OVERRIDE"
    RESET = "RESET"


class CommandType(str, Enum):
    """指令类型枚举：FSM 向执行层下发的 7 种指令。"""

    MOVE_MOTOR = "MOVE_MOTOR"
    SET_VALVE = "SET_VALVE"
    SET_PUMP = "SET_PUMP"
    SAMPLE_ACOUSTIC = "SAMPLE_ACOUSTIC"
    SWITCH_SEGMENT = "SWITCH_SEGMENT"
    FINISH = "FINISH"
    ALARM = "ALARM"


class SegmentStatus(str, Enum):
    """单个注浆段的生命周期状态枚举。"""

    PENDING = "PENDING"
    ALIGNING = "ALIGNING"
    GROUTING = "GROUTING"
    PASS = "PASS"
    RE_GROUT = "RE_GROUT"
    SKIPPED = "SKIPPED"
    DONE = "DONE"


class RockGrade(str, Enum):
    """围岩分级枚举：稳定区 / 裂隙带 / 松动圈 / 未知 / 轻微损伤。

    注：SLIGHT 为增量新增，追加在末尾，前四个成员的值与顺序完全不动（红线 R2）。
    """

    UNKNOWN = "UNKNOWN"
    STABLE = "STABLE"
    FRACTURE = "FRACTURE"
    LOOSE = "LOOSE"
    SLIGHT = "SLIGHT"   # 新增：轻微损伤（standard 模式才可判识，legacy 不产出）


@dataclass
class AcousticFeatures:
    """一段声波信号的多模态特征集合（时域/频域/衰减/反射）。"""

    rms: float = 0.0
    peak: float = 0.0
    dominant_freq_hz: float = 0.0
    velocity_m_s: float = 0.0
    attenuation_db: float = 0.0
    reflection_coeff: float = 0.0
    snr_db: float = 0.0
    sample_rate_hz: float = 0.0
    timestamp: str = ""
    # 以下两项为便于落库与速度估计而增加的扩展字段，均有默认值，不影响原有 9 字段构造
    segment_id: int = 0
    decay_alpha: float = 0.0


@dataclass
class AcousticSample:
    """一次声波采样：段号、采样率、归一化波形数组与时间戳。"""

    segment_id: int = 0
    sample_rate_hz: float = 0.0
    samples: List[float] = field(default_factory=list)
    timestamp: str = ""


@dataclass
class ThresholdConfig:
    """达标判定阈值集合：三选二规则、连续确认次数与安全上限。"""

    rms_gain_db_min: float = 1.5
    velocity_gain_pct_min: float = 5.0
    attenuation_drop_pct_min: float = 10.0
    min_rules_passed: int = 2
    consecutive_pass_count: int = 3
    max_grout_seconds: float = 30.0
    max_pressure_kpa: float = 400.0


@dataclass
class SegmentConfig:
    """单个注浆段的静态配置：深度、阀号、目标压力与浆液类型。"""

    segment_id: int = 0
    depth_mm: float = 0.0
    valve_id: int = 0
    target_pressure_kpa: float = 0.0
    grout_type: str = ""
    enabled: bool = True


@dataclass
class GroutingPlan:
    """注浆计划：一次运行的策略、段序列与判定阈值。"""

    run_id: str = ""
    strategy: str = ""
    segments: List[SegmentConfig] = field(default_factory=list)
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)


@dataclass
class Command:
    """FSM 产出的执行指令：类型 + 参数字典（不直接触碰硬件）。"""

    type: CommandType = CommandType.SAMPLE_ACOUSTIC
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Judgement:
    """达标判定结果：是否通过、置信度（0~1）与中文理由列表。"""

    passed: bool = False
    confidence: float = 0.0
    reasons: List[str] = field(default_factory=list)


@dataclass
class DecisionResult:
    """决策输出：围岩分级、注浆建议、建议压力、是否需补注与告警。

    增量字段（pressure_range_mpa / grout / control_note / standard_grade）均带默认值，
    旧构造与数据库显式字段 INSERT 不受影响（红线 R5）。
    """

    grade: RockGrade = RockGrade.UNKNOWN
    advice: str = ""
    pressure_kpa: float = 0.0
    need_more: bool = False
    warning: str = ""
    # ===== 以下为增量字段，全部带默认值，旧构造与落库零影响 =====
    pressure_range_mpa: str = ""       # 标准压力区间文案，如 "3.0~5.0 MPa（分级高压）"
    grout: str = ""                    # 标准浆液，如 "浓水泥浆/速凝复合浆液"
    control_note: str = ""             # 标准控制说明
    standard_grade: str = ""           # 标准业务等级名，如 "严重破碎/松动"


@dataclass
class HardwareStatus:
    """硬件状态快照：连接、电机位置、阀门字典、泵、压力与时间戳。"""

    connected: bool = False
    motor_position_mm: float = 0.0
    valves: Dict[int, bool] = field(default_factory=dict)
    pump_on: bool = False
    pressure_kpa: float = 0.0
    timestamp: str = ""


@dataclass
class SegmentRecord:
    """单段执行记录：状态、起止时间、补注次数与最终判定。"""

    segment_id: int = 0
    status: SegmentStatus = SegmentStatus.PENDING
    started_at: str = ""
    ended_at: str = ""
    retries: int = 0
    judgement: Judgement = field(default_factory=Judgement)


@dataclass
class RuntimeSnapshot:
    """运行时快照：观察者在每个 tick 收到的只读状态视图。"""

    state: SystemState = SystemState.IDLE
    segment_id: int = 0
    pressure_kpa: float = 0.0
    features: Optional[AcousticFeatures] = None
    grade: RockGrade = RockGrade.UNKNOWN
    advice: str = ""
    message: str = ""
    timestamp: str = ""


__all__ = [
    "AcousticFeatures",
    "AcousticSample",
    "Command",
    "CommandType",
    "DecisionResult",
    "FSMEvent",
    "GroutingPlan",
    "HardwareStatus",
    "Judgement",
    "RockGrade",
    "RuntimeSnapshot",
    "SegmentConfig",
    "SegmentRecord",
    "SegmentStatus",
    "SystemState",
    "ThresholdConfig",
    "utc_now_iso",
]
