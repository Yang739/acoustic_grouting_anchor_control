# -*- coding: utf-8 -*-
"""模块职责：GroutingFSM 状态迁移、达标切换与未达标持续注浆的单元测试。

依赖：pytest、core.models、core.fsm。
作者：寇豆码（Kou，工程师）。
"""

from __future__ import annotations

from typing import List

import pytest

from core.fsm import GroutingFSM
from core.models import (
    AcousticFeatures,
    Command,
    CommandType,
    FSMEvent,
    GroutingPlan,
    RockGrade,
    SegmentConfig,
    SystemState,
    ThresholdConfig,
)


def make_plan(threshold: ThresholdConfig) -> GroutingPlan:
    """用途：构造 3 段测试计划。"""
    return GroutingPlan(
        run_id="test-run",
        strategy="由深及浅·先微后宏",
        segments=[
            SegmentConfig(1, 300.0, 1, 180.0, "细水泥", True),
            SegmentConfig(2, 200.0, 2, 220.0, "细水泥", True),
            SegmentConfig(3, 100.0, 3, 260.0, "普通水泥", True),
        ],
        threshold=threshold,
    )


def command_types(commands: List[Command]) -> List[CommandType]:
    """用途：提取指令类型列表，便于断言。"""
    return [command.type for command in commands]


def test_start_enters_pre_scan_and_emits_sample() -> None:
    """START/start：进入 PRE_SCAN 并发出预扫描采样指令。"""
    threshold = ThresholdConfig()
    collector: List[Command] = []
    fsm = GroutingFSM(threshold, on_command=collector.append)
    assert fsm.state == SystemState.IDLE

    fsm.start(make_plan(threshold))
    assert fsm.state == SystemState.PRE_SCAN
    assert command_types(collector) == [CommandType.SAMPLE_ACOUSTIC]
    assert fsm.current_segment_index == 0
    assert len(fsm.records) == 3


def test_scan_align_and_grout_transitions() -> None:
    """预扫描→判识→对位→注浆的状态与指令链完全符合时序图。"""
    threshold = ThresholdConfig()
    fsm = GroutingFSM(threshold)
    fsm.start(make_plan(threshold))

    commands = fsm.process(FSMEvent.SCAN_DONE, {"features": AcousticFeatures(rms=0.6)})
    assert fsm.state == SystemState.IDENTIFY
    assert command_types(commands) == [CommandType.MOVE_MOTOR]
    assert commands[0].params["position_mm"] == 300.0

    commands = fsm.process(
        FSMEvent.FEATURES_READY,
        {"features": AcousticFeatures(rms=0.6), "grade": RockGrade.FRACTURE},
    )
    assert fsm.state == SystemState.ALIGN
    assert commands == []

    commands = fsm.process(FSMEvent.ALIGNED, {"position": 300.0})
    assert fsm.state == SystemState.GROUTING
    assert command_types(commands) == [
        CommandType.SET_VALVE,
        CommandType.SET_PUMP,
        CommandType.SAMPLE_ACOUSTIC,
    ]
    assert commands[0].params["open"] is True
    assert commands[1].params["pressure_kpa"] == 180.0
    assert fsm.snapshot().state == SystemState.GROUTING
    assert fsm.snapshot().grade == RockGrade.FRACTURE


def test_not_passed_keeps_grouting_without_commands() -> None:
    """未达标：保持 GROUTING 并持续注浆，不产生停机指令。"""
    threshold = ThresholdConfig(consecutive_pass_count=3)
    fsm = GroutingFSM(threshold)
    fsm.start(make_plan(threshold))
    fsm.process(FSMEvent.SCAN_DONE, {})
    fsm.process(FSMEvent.FEATURES_READY, {})
    fsm.process(FSMEvent.ALIGNED, {})

    commands = fsm.process(FSMEvent.JUDGEMENT, {"passed": False})
    assert fsm.state == SystemState.GROUTING
    assert commands == []
    assert fsm.records[0].retries == 1


def test_three_consecutive_pass_switches_to_next_segment() -> None:
    """连续 3 次达标才切换；切换后压力/阀号指向下一段。"""
    threshold = ThresholdConfig(consecutive_pass_count=3)
    fsm = GroutingFSM(threshold)
    fsm.start(make_plan(threshold))
    fsm.process(FSMEvent.SCAN_DONE, {})
    fsm.process(FSMEvent.FEATURES_READY, {})
    fsm.process(FSMEvent.ALIGNED, {})

    for _ in range(2):
        commands = fsm.process(FSMEvent.JUDGEMENT, {"passed": True})
        assert fsm.state == SystemState.GROUTING
        assert commands == []

    commands = fsm.process(FSMEvent.JUDGEMENT, {"passed": True})
    assert fsm.state == SystemState.SWITCHING
    assert CommandType.SET_PUMP in command_types(commands)
    assert fsm.records[0].status.value == "PASS"

    commands = fsm.process("SWITCH_SEGMENT", {})
    assert fsm.state == SystemState.ALIGN
    assert fsm.current_segment_index == 1
    assert CommandType.SWITCH_SEGMENT in command_types(commands)
    assert CommandType.MOVE_MOTOR in command_types(commands)
    assert commands[0].params["open"] is False  # 先关闭旧阀

    commands = fsm.process(FSMEvent.ALIGNED, {})
    assert fsm.state == SystemState.GROUTING
    pump = [cmd for cmd in commands if cmd.type == CommandType.SET_PUMP][0]
    assert pump.params["pressure_kpa"] == 220.0
    valve = [cmd for cmd in commands if cmd.type == CommandType.SET_VALVE][0]
    assert valve.params["segment_id"] == 2


def test_pass_counter_resets_after_failed_judgement() -> None:
    """一次未达标会清零连续计数，防止抖动误切换。"""
    threshold = ThresholdConfig(consecutive_pass_count=3)
    fsm = GroutingFSM(threshold)
    fsm.start(make_plan(threshold))
    fsm.process(FSMEvent.SCAN_DONE, {})
    fsm.process(FSMEvent.FEATURES_READY, {})
    fsm.process(FSMEvent.ALIGNED, {})
    fsm.process(FSMEvent.JUDGEMENT, {"passed": True})
    fsm.process(FSMEvent.JUDGEMENT, {"passed": True})
    fsm.process(FSMEvent.JUDGEMENT, {"passed": False})
    commands = fsm.process(FSMEvent.JUDGEMENT, {"passed": True})
    assert fsm.state == SystemState.GROUTING
    assert commands == []


def test_last_segment_pass_completes_run() -> None:
    """最后一段达标后进入 COMPLETED 并发出 FINISH。"""
    threshold = ThresholdConfig(consecutive_pass_count=1)
    fsm = GroutingFSM(threshold)
    plan = make_plan(threshold)
    plan.segments = plan.segments[:1]
    fsm.start(plan)
    fsm.process(FSMEvent.SCAN_DONE, {})
    fsm.process(FSMEvent.FEATURES_READY, {})
    fsm.process(FSMEvent.ALIGNED, {})

    commands = fsm.process(FSMEvent.JUDGEMENT, {"passed": True})
    assert fsm.state == SystemState.COMPLETED
    assert CommandType.FINISH in command_types(commands)
    assert fsm.is_finished() is True


def test_timeout_and_reset() -> None:
    """超时转 FAULT 并发 ALARM；RESET 回到 IDLE。"""
    threshold = ThresholdConfig(max_grout_seconds=1.0)
    fsm = GroutingFSM(threshold)
    fsm.start(make_plan(threshold))
    commands = fsm.process(FSMEvent.GROUT_TICK, {"elapsed_s": 2.0})
    assert fsm.state == SystemState.FAULT
    assert CommandType.ALARM in command_types(commands)
    assert fsm.is_finished() is True

    fsm.process(FSMEvent.RESET, {})
    assert fsm.state == SystemState.IDLE
    assert fsm.records == []
    assert fsm.current_segment_index == 0


def test_manual_override_and_stop() -> None:
    """人工接管转 MANUAL；STOP 转 COMPLETED 并停泵。"""
    threshold = ThresholdConfig()
    fsm = GroutingFSM(threshold)
    fsm.start(make_plan(threshold))
    commands = fsm.process(FSMEvent.MANUAL_OVERRIDE, {})
    assert fsm.state == SystemState.MANUAL
    assert CommandType.SET_PUMP in command_types(commands)

    fsm.process(FSMEvent.RESET, {})
    fsm.start(make_plan(threshold))
    commands = fsm.process(FSMEvent.STOP, {})
    assert fsm.state == SystemState.COMPLETED
    assert CommandType.FINISH in command_types(commands)


def test_unknown_event_is_ignored() -> None:
    """未知事件被静默忽略，不改变状态。"""
    threshold = ThresholdConfig()
    fsm = GroutingFSM(threshold)
    fsm.start(make_plan(threshold))
    commands = fsm.process("NOT_A_REAL_EVENT", {})
    assert commands == []
    assert fsm.state == SystemState.PRE_SCAN


if __name__ == "__main__":  # 便于学生直接 python tests/test_fsm.py
    raise SystemExit(pytest.main([__file__]))
