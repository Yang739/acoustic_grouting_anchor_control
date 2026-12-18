# -*- coding: utf-8 -*-
"""模块职责：GroutingFSM 事件驱动闭环状态机，只改变自身状态并产出 Command 指令。

依赖：core.models（枚举/数据类）与标准库 typing。
作者：寇豆码（Kou，工程师）。
关键约定：
    1. FSM 绝不触碰硬件、数据库、GUI；它是可独立单测的纯逻辑部件；
    2. process(event, payload) 返回本次事件产生的指令列表，同时可通过 on_command 回调推送；
    3. 11 个状态见 SystemState；10 个正式事件见 FSMEvent；
       时序图中的"SWITCH_SEGMENT"是段切换伪事件，以字符串形式额外接受（不占正式事件名额）；
    4. 达标三选二 + 连续 N 次确认：达标且有下一段转 SWITCHING，否则转 COMPLETED；
       未达标保持 GROUTING 持续注浆（返回空指令列表）。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Union

from .models import (
    AcousticFeatures,
    Command,
    CommandType,
    DecisionResult,
    FSMEvent,
    GroutingPlan,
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

# 事件参数类型：正式枚举，或时序图使用的 "SWITCH_SEGMENT" 字符串伪事件
EventLike = Union[FSMEvent, str]

# 状态到中文说明的映射，供快照 message 使用
_STATE_MESSAGES: Dict[SystemState, str] = {
    SystemState.IDLE: "待机，等待启动",
    SystemState.PRE_SCAN: "正在声波预扫描",
    SystemState.IDENTIFY: "正在判识围岩并制定策略",
    SystemState.ALIGN: "电机对位中",
    SystemState.GROUTING: "注浆执行中",
    SystemState.DETECTING: "实时声波检测中",
    SystemState.JUDGING: "达标判定中",
    SystemState.SWITCHING: "达标，准备切换下一段",
    SystemState.COMPLETED: "全部注浆完成",
    SystemState.FAULT: "故障停机",
    SystemState.MANUAL: "人工接管中",
}


class GroutingFSM:
    """闭环状态机：事件驱动状态迁移 + 纯指令产出，可脱离硬件单测。"""

    def __init__(
        self,
        threshold: ThresholdConfig,
        on_command: Optional[Callable[[Command], None]] = None,
    ) -> None:
        """用途：构造处于 IDLE 的状态机，threshold 来自配置，on_command 为可选的指令回调。"""
        self.state: SystemState = SystemState.IDLE
        self.current_segment_index: int = 0
        self.records: List[SegmentRecord] = []
        self._threshold: ThresholdConfig = threshold
        self._consecutive_pass: int = 0
        self._on_command: Optional[Callable[[Command], None]] = on_command
        self._plan: Optional[GroutingPlan] = None
        self._message: str = _STATE_MESSAGES[SystemState.IDLE]
        self._features: Optional[AcousticFeatures] = None
        self._grade: RockGrade = RockGrade.UNKNOWN
        self._advice: str = ""
        self._pressure_kpa: float = 0.0
        self._elapsed_grout_s: float = 0.0
        self._last_judgement: Judgement = Judgement()
        self._emitted: List[Command] = []

    # ---------- 内部辅助方法 ----------

    def _emit(self, cmd_type: CommandType, params: Optional[Dict[str, Any]] = None) -> Command:
        """用途：生成一条指令，记录到本次事件产出列表并推送给 on_command 回调。"""
        command = Command(type=cmd_type, params=dict(params or {}))
        self._emitted.append(command)
        if self._on_command is not None:
            self._on_command(command)
        return command

    def _enter_state(self, next_state: SystemState) -> None:
        """用途：切换状态并同步更新中文提示信息。"""
        self.state = next_state
        self._message = _STATE_MESSAGES.get(next_state, "")

    def _current_segment(self) -> SegmentConfig:
        """用途：取得当前段配置；无计划或索引越界时返回安全的空配置。"""
        if self._plan is None or not self._plan.segments:
            return SegmentConfig()
        index = min(max(self.current_segment_index, 0), len(self._plan.segments) - 1)
        return self._plan.segments[index]

    def _has_next_segment(self) -> bool:
        """用途：判断当前段之后是否还有可注浆的下一段。"""
        if self._plan is None:
            return False
        return self.current_segment_index + 1 < len(self._plan.segments)

    def _current_record(self) -> Optional[SegmentRecord]:
        """用途：取得当前段对应的执行记录，供更新状态/判定使用。"""
        segment = self._current_segment()
        for record in self.records:
            if record.segment_id == segment.segment_id:
                return record
        return None

    def _mark_record(self, status: SegmentStatus) -> None:
        """用途：更新当前段记录的状态，并在开始/结束时补齐时间戳。"""
        record = self._current_record()
        if record is None:
            return
        record.status = status
        now = utc_now_iso()
        if not record.started_at and status in (
            SegmentStatus.ALIGNING,
            SegmentStatus.GROUTING,
        ):
            record.started_at = now
        if status in (SegmentStatus.PASS, SegmentStatus.DONE, SegmentStatus.SKIPPED):
            record.ended_at = now

    def _fault(self, reason: str) -> List[Command]:
        """用途：统一故障处理：转 FAULT、写提示、发 ALARM 指令。"""
        self._enter_state(SystemState.FAULT)
        self._message = f"故障停机：{reason}"
        self._emit(CommandType.ALARM, {"reason": reason, "level": "ERROR"})
        return list(self._emitted)

    # ---------- 公开接口 ----------

    def start(self, plan: GroutingPlan) -> None:
        """用途：装载注浆计划、初始化各段记录，并进入 PRE_SCAN 发出预扫描采样指令。"""
        self._plan = plan
        self.current_segment_index = 0
        self.records = [
            SegmentRecord(segment_id=segment.segment_id, status=SegmentStatus.PENDING)
            for segment in plan.segments
        ]
        self._consecutive_pass = 0
        self._elapsed_grout_s = 0.0
        self._features = None
        self._grade = RockGrade.UNKNOWN
        self._advice = ""
        self._pressure_kpa = 0.0
        self._last_judgement = Judgement()
        self._emitted = []
        self._enter_state(SystemState.PRE_SCAN)
        self._emit(
            CommandType.SAMPLE_ACOUSTIC,
            {"segment_id": self._current_segment().segment_id, "purpose": "pre_scan"},
        )

    def process(self, event: EventLike, payload: Optional[Dict[str, Any]] = None) -> List[Command]:
        """用途：处理一个事件，迁移状态并返回本次产生的指令列表；绝不抛异常给调用方。"""
        data: Dict[str, Any] = dict(payload or {})
        self._emitted = []
        event_name = event.value if isinstance(event, FSMEvent) else str(event).strip().upper()

        # 终态守卫：FAULT / COMPLETED 是停机终态，只能由 RESET 脱离。
        # 迟到的 JUDGEMENT 等事件不得把故障停机或已完成的闭环错误拉回注浆态。
        if self.state in (SystemState.FAULT, SystemState.COMPLETED) and event_name != "RESET":
            self._message = f"当前处于 {self.state.value} 终态，忽略事件 {event_name}"
            return list(self._emitted)

        # 同步外部传入的可观察数据（特征、分级、建议、压力）
        if "features" in data and isinstance(data["features"], AcousticFeatures):
            self._features = data["features"]
        if "grade" in data and isinstance(data["grade"], RockGrade):
            self._grade = data["grade"]
        if "advice" in data and isinstance(data["advice"], DecisionResult):
            self._advice = data["advice"].advice
            self._pressure_kpa = data["advice"].pressure_kpa
        if "pressure_kpa" in data:
            try:
                self._pressure_kpa = float(data["pressure_kpa"])
            except (TypeError, ValueError):
                pass

        if event_name == "START":
            plan = data.get("plan")
            if isinstance(plan, GroutingPlan):
                self.start(plan)
            elif self._plan is None:
                self._message = "尚未装载注浆计划，无法启动"
            else:
                self._enter_state(SystemState.PRE_SCAN)
                self._emit(
                    CommandType.SAMPLE_ACOUSTIC,
                    {"segment_id": self._current_segment().segment_id, "purpose": "pre_scan"},
                )

        elif event_name == "SCAN_DONE":
            segment = self._current_segment()
            self._mark_record(SegmentStatus.ALIGNING)
            self._enter_state(SystemState.IDENTIFY)
            self._message = "预扫描完成，正在判识并开始对位"
            self._emit(
                CommandType.MOVE_MOTOR,
                {"position_mm": segment.depth_mm, "segment_id": segment.segment_id},
            )

        elif event_name == "FEATURES_READY":
            # 判识完成 → ALIGN；电机在 SCAN_DONE 时已收到 MOVE_MOTOR，此处不重复下发
            self._enter_state(SystemState.ALIGN)
            self._message = "围岩判识完成，等待对位确认"

        elif event_name == "ALIGNED":
            segment = self._current_segment()
            try:
                position = float(data.get("position", segment.depth_mm))
            except (TypeError, ValueError):
                position = segment.depth_mm
            self._mark_record(SegmentStatus.GROUTING)
            self._enter_state(SystemState.GROUTING)
            self._message = f"第 {segment.segment_id} 段对位完成（{position:g}mm），开始注浆与检测"
            self._emit(
                CommandType.SET_VALVE,
                {
                    "segment_id": segment.segment_id,
                    "valve_id": segment.valve_id,
                    "open": True,
                },
            )
            self._emit(
                CommandType.SET_PUMP,
                {
                    "on": True,
                    "pressure_kpa": segment.target_pressure_kpa,
                    "grout_type": segment.grout_type,
                },
            )
            self._emit(
                CommandType.SAMPLE_ACOUSTIC,
                {"segment_id": segment.segment_id, "purpose": "detect"},
            )

        elif event_name == "GROUT_TICK":
            try:
                elapsed = float(data.get("elapsed_s", 0.0))
            except (TypeError, ValueError):
                elapsed = 0.0
            self._elapsed_grout_s += max(0.0, elapsed)
            if self._elapsed_grout_s > self._threshold.max_grout_seconds:
                return self._fault(f"单段注浆超时 {self._elapsed_grout_s:.1f}s")
            if self.state in (SystemState.GROUTING, SystemState.DETECTING, SystemState.JUDGING):
                self._enter_state(SystemState.DETECTING)
                self._emit(
                    CommandType.SAMPLE_ACOUSTIC,
                    {
                        "segment_id": self._current_segment().segment_id,
                        "purpose": "detect",
                    },
                )

        elif event_name == "JUDGEMENT":
            judgement = data.get("judgement")
            if not isinstance(judgement, Judgement):
                passed = bool(data.get("passed", False))
                confidence = float(data.get("confidence", 1.0 if passed else 0.0))
                reasons = list(data.get("reasons", []))
                judgement = Judgement(passed=passed, confidence=confidence, reasons=reasons)
            self._last_judgement = judgement
            record = self._current_record()
            if record is not None:
                record.judgement = judgement

            # 硬安全约束：超压 / 超时优先转 FAULT
            if self._pressure_kpa > self._threshold.max_pressure_kpa:
                return self._fault(f"压力超限 {self._pressure_kpa:.1f}kPa")
            if self._elapsed_grout_s > self._threshold.max_grout_seconds:
                return self._fault(f"单段注浆超时 {self._elapsed_grout_s:.1f}s")

            segment = self._current_segment()
            if judgement.passed:
                self._consecutive_pass += 1
                if self._consecutive_pass >= max(1, self._threshold.consecutive_pass_count):
                    self._mark_record(SegmentStatus.PASS)
                    self._emit(CommandType.SET_PUMP, {"on": False, "pressure_kpa": 0.0})
                    if self._has_next_segment():
                        self._enter_state(SystemState.SWITCHING)
                        self._message = (
                            f"第 {segment.segment_id} 段达标（连续 {self._consecutive_pass} 次），"
                            "准备切换下一段"
                        )
                    else:
                        self._enter_state(SystemState.COMPLETED)
                        self._mark_record(SegmentStatus.DONE)
                        self._emit(CommandType.FINISH, {"reason": "all_segments_passed"})
                        self._message = "全部段落达标，注浆完成"
                else:
                    self._enter_state(SystemState.GROUTING)
                    self._message = (
                        f"达标确认中 {self._consecutive_pass}/"
                        f"{self._threshold.consecutive_pass_count}，继续注浆观察"
                    )
            else:
                # 未达标：清零连续计数，保持 GROUTING 持续注浆，不产生停机指令
                self._consecutive_pass = 0
                self._mark_record(SegmentStatus.GROUTING)
                record = self._current_record()
                if record is not None:
                    record.retries += 1
                self._enter_state(SystemState.GROUTING)
                self._message = f"第 {segment.segment_id} 段未达标，持续注浆"

        elif event_name == "SWITCH_SEGMENT":
            # 时序图中的段切换伪事件：关闭旧阀 → 索引前移 → 移动电机 → ALIGN
            if not self._has_next_segment():
                self._enter_state(SystemState.COMPLETED)
                self._emit(CommandType.FINISH, {"reason": "no_more_segments"})
                return list(self._emitted)
            old_segment = self._current_segment()
            self._emit(
                CommandType.SET_VALVE,
                {
                    "segment_id": old_segment.segment_id,
                    "valve_id": old_segment.valve_id,
                    "open": False,
                },
            )
            self.current_segment_index += 1
            new_segment = self._current_segment()
            self._mark_record(SegmentStatus.ALIGNING)
            self._emit(
                CommandType.SWITCH_SEGMENT,
                {
                    "segment_id": new_segment.segment_id,
                    "valve_id": new_segment.valve_id,
                },
            )
            self._emit(
                CommandType.MOVE_MOTOR,
                {"position_mm": new_segment.depth_mm, "segment_id": new_segment.segment_id},
            )
            self._consecutive_pass = 0
            self._elapsed_grout_s = 0.0
            self._enter_state(SystemState.ALIGN)
            self._message = f"已切换至第 {new_segment.segment_id} 段，等待对位"

        elif event_name == "TIMEOUT":
            return self._fault(str(data.get("reason", "发生超时或硬件异常")))

        elif event_name == "STOP":
            self._emit(CommandType.SET_PUMP, {"on": False, "pressure_kpa": 0.0})
            self._emit(CommandType.FINISH, {"reason": "operator_stop"})
            self._enter_state(SystemState.COMPLETED)
            self._message = "人工停止，流程已结束"

        elif event_name == "MANUAL_OVERRIDE":
            self._emit(CommandType.SET_PUMP, {"on": False, "pressure_kpa": 0.0})
            self._enter_state(SystemState.MANUAL)
            self._message = "已切换人工接管，泵已安全停机"

        elif event_name == "RESET":
            self.reset()

        else:
            # 未知事件：静默忽略，保证闭环不被意外事件打断
            self._message = f"忽略未知事件：{event_name}"

        return list(self._emitted)

    def snapshot(self) -> RuntimeSnapshot:
        """用途：生成当前状态快照，供 CLI 打印与 GUI 刷新（观察者只读）。"""
        return RuntimeSnapshot(
            state=self.state,
            segment_id=self._current_segment().segment_id,
            pressure_kpa=self._pressure_kpa,
            features=self._features,
            grade=self._grade,
            advice=self._advice,
            message=self._message,
            timestamp=utc_now_iso(),
        )

    def is_finished(self) -> bool:
        """用途：判断闭环是否已结束（完成或故障停机）。"""
        return self.state in (SystemState.COMPLETED, SystemState.FAULT)

    def reset(self) -> None:
        """用途：清空计划与记录并回到 IDLE，便于重复演示或重新开始。"""
        self.state = SystemState.IDLE
        self.current_segment_index = 0
        self.records = []
        self._plan = None
        self._consecutive_pass = 0
        self._elapsed_grout_s = 0.0
        self._features = None
        self._grade = RockGrade.UNKNOWN
        self._advice = ""
        self._pressure_kpa = 0.0
        self._last_judgement = Judgement()
        self._emitted = []
        self._message = _STATE_MESSAGES[SystemState.IDLE]


__all__ = ["GroutingFSM", "EventLike"]
