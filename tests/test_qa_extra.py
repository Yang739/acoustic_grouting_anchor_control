# -*- coding: utf-8 -*-
"""模块职责：QA 独立补充测试——针对现有测试覆盖盲区与可疑边界做证伪验证。

依赖：pytest、NumPy、core/hal/comm/data/host 各层。
作者：严过关（Yan，QA）。
覆盖重点：
    1. FSM 终态（FAULT/COMPLETED）的事件隔离与非法事件守卫；
    2. 三选二判定在 min_rules_passed=1/3、阈值等号、零基线的边界；
    3. denoise 常数/空/短/极短信号的有限值鲁棒性；
    4. 端到端两次运行的逐样本内容级确定性（非仅样本数）；
    5. 通信帧 decode_many 多帧/坏帧混合、超长 payload、非法指令帧；
    6. 数据层外键级联删除、事务回滚、降采样边界；
    7. 控制器观察者异常隔离与硬件异常降级到 FAULT。
"""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from comm.frame import MAX_FRAME_BYTES, MAX_WAVEFORM_FRAME_BYTES, FrameCodec, FrameType
from config.settings import DEFAULT_CONFIG, deep_merge
from core.acoustic import AcousticProcessor
from core.decision import DecisionEngine
from core.fsm import GroutingFSM
from core.models import (
    AcousticFeatures,
    CommandType,
    FSMEvent,
    GroutingPlan,
    Judgement,
    RockGrade,
    SegmentConfig,
    SystemState,
    ThresholdConfig,
)
from data.repository import MAX_WAVE_POINTS, DataRepository
from hal.simulated import SimulatedHardware


# ---------- 公共夹具 ----------

def one_segment_plan(threshold: ThresholdConfig) -> GroutingPlan:
    """用途：构造单段计划，聚焦单段状态边界。"""
    return GroutingPlan(
        run_id="qa-extra",
        strategy="QA 边界验证",
        segments=[SegmentConfig(1, 300.0, 1, 180.0, "细水泥", True)],
        threshold=threshold,
    )


def to_grouting(fsm: GroutingFSM) -> None:
    """用途：把 FSM 推到 GROUTING 状态（跳过预扫描链）。"""
    for event in (FSMEvent.SCAN_DONE, FSMEvent.FEATURES_READY, FSMEvent.ALIGNED):
        fsm.process(event, {})


# ---------- 1. FSM 终态隔离 ----------

def test_fault_isolated_from_judgement_pass() -> None:
    """FAULT 是停机终态：再收到达标判定也不得离开 FAULT（只能 RESET 恢复）。"""
    threshold = ThresholdConfig()
    fsm = GroutingFSM(threshold)
    fsm.start(one_segment_plan(threshold))
    fsm.process(FSMEvent.TIMEOUT, {"reason": "硬件异常"})
    assert fsm.state == SystemState.FAULT

    commands = fsm.process(FSMEvent.JUDGEMENT, {"passed": True})
    assert fsm.state == SystemState.FAULT, (
        "FAULT 终态被 JUDGEMENT(passed=True) 错误拉回，违反故障停机契约"
    )
    assert all(cmd.type != CommandType.SET_PUMP for cmd in commands)


def test_fault_isolated_from_judgement_fail() -> None:
    """FAULT 终态：未达标判定也不得把状态改回 GROUTING。"""
    threshold = ThresholdConfig()
    fsm = GroutingFSM(threshold)
    fsm.start(one_segment_plan(threshold))
    fsm.process(FSMEvent.TIMEOUT, {"reason": "硬件异常"})

    fsm.process(FSMEvent.JUDGEMENT, {"passed": False})
    assert fsm.state == SystemState.FAULT


def test_completed_isolated_from_judgement_fail() -> None:
    """COMPLETED 终态：未达标判定不得把已完成的运行拉回 GROUTING。"""
    threshold = ThresholdConfig(consecutive_pass_count=1)
    fsm = GroutingFSM(threshold)
    fsm.start(one_segment_plan(threshold))
    to_grouting(fsm)
    fsm.process(FSMEvent.JUDGEMENT, {"passed": True})
    assert fsm.state == SystemState.COMPLETED

    fsm.process(FSMEvent.JUDGEMENT, {"passed": False})
    assert fsm.state == SystemState.COMPLETED, (
        "COMPLETED 终态被 JUDGEMENT(passed=False) 错误拉回 GROUTING"
    )


def test_reset_recovers_from_fault() -> None:
    """RESET 是唯一允许从 FAULT 脱离的事件，回到 IDLE 且清空记录。"""
    threshold = ThresholdConfig()
    fsm = GroutingFSM(threshold)
    fsm.start(one_segment_plan(threshold))
    fsm.process(FSMEvent.TIMEOUT, {"reason": "x"})
    commands = fsm.process(FSMEvent.RESET, {})
    assert fsm.state == SystemState.IDLE
    assert commands == []
    assert fsm.records == []


def test_fault_takes_priority_over_pass_on_overpressure() -> None:
    """硬安全约束：JUDGEMENT 携带超压压力时，达标也必须让位给 FAULT。"""
    threshold = ThresholdConfig(max_pressure_kpa=400.0)
    fsm = GroutingFSM(threshold)
    fsm.start(one_segment_plan(threshold))
    to_grouting(fsm)
    commands = fsm.process(
        FSMEvent.JUDGEMENT, {"passed": True, "pressure_kpa": 450.0}
    )
    assert fsm.state == SystemState.FAULT
    assert CommandType.ALARM in [cmd.type for cmd in commands]


def test_grout_tick_timeout_from_any_state() -> None:
    """超时在任何状态都优先转 FAULT（即便尚未进入 GROUTING）。"""
    threshold = ThresholdConfig(max_grout_seconds=1.0)
    fsm = GroutingFSM(threshold)
    fsm.start(one_segment_plan(threshold))
    commands = fsm.process(FSMEvent.GROUT_TICK, {"elapsed_s": 5.0})
    assert fsm.state == SystemState.FAULT
    assert CommandType.ALARM in [cmd.type for cmd in commands]


# ---------- 2. 三选二判定边界 ----------

@pytest.mark.parametrize(
    "min_rules, rms, velocity, attenuation, expected",
    [
        (1, 1.3, 1800.0, 0.4, True),    # 仅 RMS 满足，min=1 → 通过
        (1, 1.0, 1800.0, 0.4, False),   # 0 条满足 → 不通过
        (2, 1.3, 1900.0, 0.4, True),    # 2 条满足，min=2 → 通过
        (2, 1.3, 1800.0, 0.4, False),   # 1 条满足，min=2 → 不通过
        (3, 1.3, 1900.0, 0.1, True),    # 3 条满足，min=3 → 通过
        (3, 1.3, 1900.0, 0.4, False),   # 2 条满足，min=3 → 不通过
    ],
)
def test_judge_min_rules_boundary(
    min_rules: int, rms: float, velocity: float, attenuation: float, expected: bool
) -> None:
    """三选二：min_rules_passed=1/2/3 各档位按满足条数正确判定。"""
    processor = AcousticProcessor()
    processor.set_baseline(
        AcousticFeatures(rms=1.0, velocity_m_s=1800.0, attenuation_db=0.4)
    )
    threshold = ThresholdConfig(min_rules_passed=min_rules)
    features = AcousticFeatures(
        rms=rms, velocity_m_s=velocity, attenuation_db=attenuation
    )
    judgement = processor.judge(features, threshold)
    assert judgement.passed is expected


def test_judge_threshold_equality_is_inclusive() -> None:
    """阈值边界：恰好等于门限（>=）应判满足，验证闭合区间语义。"""
    processor = AcousticProcessor()
    # 衰减用 10.0→9.0：(10-9)/10*100 可精确得 10.000000000000002，避开 1.0-0.9 的浮点误差
    processor.set_baseline(
        AcousticFeatures(rms=1.0, velocity_m_s=1000.0, attenuation_db=10.0)
    )
    # RMS 增益门限 1.5dB：取 rms=10^(1.5/20)，使 20*log10(rms/baseline) 恰为 1.5dB
    rms_at_threshold = 10.0 ** (1.5 / 20.0)
    # 声速提升门限 5%：1050.0 相对 1000.0 恰为 +5%
    judgement = processor.judge(
        AcousticFeatures(
            rms=rms_at_threshold,
            velocity_m_s=1050.0,
            attenuation_db=9.0,
        ),
        ThresholdConfig(min_rules_passed=3),
    )
    assert judgement.passed is True, "恰好达到三条门限应判达标（>= 语义）"


def test_judge_with_zero_baseline_attenuation() -> None:
    """零基线：baseline.attenuation_db=0 时不得除零崩溃，且结果有限。"""
    processor = AcousticProcessor()
    processor.set_baseline(
        AcousticFeatures(rms=0.0, velocity_m_s=0.0, attenuation_db=0.0)
    )
    judgement = processor.judge(
        AcousticFeatures(rms=1.0, velocity_m_s=1800.0, attenuation_db=0.5),
        ThresholdConfig(),
    )
    assert isinstance(judgement, Judgement)
    assert math.isfinite(judgement.confidence)
    assert 0.0 <= judgement.confidence <= 1.0


# ---------- 3. denoise 边界鲁棒性 ----------

@pytest.mark.parametrize("name, signal", [
    ("empty", []),
    ("short", [1.0, 2.0, 3.0]),
    ("constant", [1.0] * 1000),
    ("zeros", [0.0] * 1000),
])
def test_denoise_edge_signals_are_finite(name: str, signal: List[float]) -> None:
    """去噪边界：空/短/常数/全零信号均不得产生 NaN 或 Inf。"""
    result = AcousticProcessor().denoise(signal)
    assert len(result) == len(signal)
    assert all(math.isfinite(value) for value in result), f"{name} 去噪出现非有限值"


# ---------- 4. 端到端确定性（内容级） ----------

def write_qa_config(tmp_path: Path, name: str) -> str:
    """用途：写基于默认值的测试配置，指向临时库与日志。"""
    config: Dict[str, Any] = deep_merge(DEFAULT_CONFIG, {})
    config["simulation"]["seed"] = 42
    config["simulation"]["fill_seconds"] = 1.5
    config["simulation"]["noise_amplitude"] = 0.02
    config["acoustic"]["threshold"]["consecutive_pass_count"] = 2
    config["database"]["path"] = str(tmp_path / name / "g.db")
    config["logging"]["file"] = str(tmp_path / name / "r.log")
    config["logging"]["level"] = "WARNING"
    config_path = tmp_path / name / "settings.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    return str(config_path)


def run_and_collect_samples(config_path: str):
    """用途：跑完闭环并返回逐样本(段号,RMS,声速,衰减,波形)的内容指纹。"""
    from host.controller import GroutingController

    controller = GroutingController(config_path=config_path)
    controller.initialize()
    controller.run(max_seconds=12.0)
    rows = controller.repository.conn.execute(
        "SELECT segment_id, rms, peak, velocity_m_s, attenuation_db, waveform "
        "FROM acoustic_samples WHERE run_id=? ORDER BY id",
        (controller.run_id,),
    ).fetchall()
    fingerprint = [
        (
            row["segment_id"],
            round(row["rms"], 9),
            round(row["peak"], 9),
            round(row["velocity_m_s"], 9),
            round(row["attenuation_db"], 9),
            row["waveform"],
        )
        for row in rows
    ]
    controller.repository.close()
    return fingerprint


def test_end_to_end_determinism_is_content_identical(tmp_path: Path) -> None:
    """确定性（强）：seed=42 时两次完整闭环的每条样本内容与波形完全一致。"""
    first = run_and_collect_samples(write_qa_config(tmp_path, "run_a"))
    second = run_and_collect_samples(write_qa_config(tmp_path, "run_b"))
    assert len(first) == len(second) > 0
    assert first == second, "两次运行的逐样本内容不一致，确定性承诺不成立"


def test_different_seed_produces_different_waveform() -> None:
    """确定性反向：不同 seed 应产生不同波形，证明 seed 参数确实生效。"""
    config = {
        "simulation": {
            "sample_rate_hz": 10000,
            "fill_seconds": 2.0,
            "noise_amplitude": 0.05,
            "base_velocity_m_s": 1800.0,
        }
    }
    hardware_a = SimulatedHardware(config=config, seed=42)
    hardware_b = SimulatedHardware(config=config, seed=999)
    for hardware in (hardware_a, hardware_b):
        hardware.connect()
        hardware.set_valve(1, True)
        hardware.set_pump(True, 180.0)
    wave_a = hardware_a.sample_acoustic(0.1, 10000).samples
    wave_b = hardware_b.sample_acoustic(0.1, 10000).samples
    assert wave_a != wave_b


# ---------- 5. 通信帧容错 ----------

def test_decode_many_mixed_frames_keeps_order() -> None:
    """多帧解码：坏帧被跳过，有效帧按到达顺序保留，不抛异常。"""
    codec = FrameCodec()
    good1 = codec.encode(FrameType.HEARTBEAT, {"n": 1}, 1)
    good2 = codec.encode(FrameType.STATUS, {"n": 2}, 2)
    mixed = good1 + b"{bad json}\n" + b"\n" + good2
    frames = codec.decode_many(mixed)
    assert [frame["type"] for frame in frames] == ["HEARTBEAT", "STATUS"]
    assert [frame["seq"] for frame in frames] == [1, 2]


def test_decode_accepts_large_waveform_frame() -> None:
    """波形帧：超过 8KB 控制帧上限但未超 64KB 波形帧上限的 SCAN_DATA 帧正常解码。"""
    codec = FrameCodec()
    large = codec.encode(FrameType.SCAN_DATA, {"samples": [1.0] * 3000}, 1)
    assert len(large) > MAX_FRAME_BYTES
    assert len(large) < MAX_WAVEFORM_FRAME_BYTES
    frame = codec.decode(large)
    assert frame["type"] == "SCAN_DATA"
    assert len(frame["payload"]["samples"]) == 3000


def test_decode_skips_oversized_payload_frame() -> None:
    """超长帧：超过 64KB 波形帧上限的帧被静默跳过并计数。"""
    codec = FrameCodec()
    oversized = codec.encode(FrameType.SCAN_DATA, {"samples": [1.0] * 20000}, 1)
    assert len(oversized) > MAX_WAVEFORM_FRAME_BYTES
    assert codec.decode(oversized) == {}
    assert codec.skipped_too_long >= 1


def test_decode_skips_oversized_control_frame() -> None:
    """超长控制帧：非波形帧超过 8KB 控制帧上限时同样被静默跳过并计数。"""
    codec = FrameCodec()
    oversized = codec.encode(FrameType.STATUS, {"blob": "x" * (MAX_FRAME_BYTES + 100)}, 1)
    assert len(oversized) > MAX_FRAME_BYTES
    assert codec.decode(oversized) == {}
    assert codec.skipped_too_long >= 1


def test_parse_command_rejects_missing_and_non_dict_payload() -> None:
    """非法指令帧：缺 cmd / payload 非对象均抛 ValueError，不返回半成品。"""
    codec = FrameCodec()
    with pytest.raises(ValueError):
        codec.parse_command(
            b'{"type":"COMMAND","seq":1,"ts":"t","payload":{"pressure_kpa":1}}\n'
        )
    with pytest.raises(ValueError):
        codec.parse_command(
            b'{"type":"COMMAND","seq":1,"ts":"t","payload":"not-object"}\n'
        )


# ---------- 6. 数据层边界 ----------

def make_repo(tmp_path: Path) -> DataRepository:
    """用途：在临时目录构造已建表的仓储。"""
    repo = DataRepository(str(tmp_path / "nested" / "qa.db"))
    repo.init_schema()
    return repo


def test_foreign_key_cascade_delete(tmp_path: Path) -> None:
    """外键级联：删除 run 时子表样本/决策/事件/段记录一并清除。"""
    repo = make_repo(tmp_path)
    run_id = repo.create_run(
        GroutingPlan(
            run_id="cascade",
            segments=[SegmentConfig(1, 300, 1, 180, "细水泥", True)],
        ),
        "simulated",
    )
    repo.insert_sample(
        run_id, 1,
        __import__("core.models", fromlist=["AcousticSample"]).AcousticSample(
            segment_id=1, sample_rate_hz=10000.0, samples=[0.1] * 10
        ),
        AcousticFeatures(rms=0.1),
    )
    repo.insert_decision(
        run_id, 1,
        __import__("core.models", fromlist=["DecisionResult"]).DecisionResult(
            grade=RockGrade.STABLE
        ),
    )
    repo.log_event(run_id, "INFO", "cascade test")
    assert repo.count_samples(run_id) == 1

    repo.conn.execute("DELETE FROM runs WHERE run_id=?", (run_id,))
    repo.conn.commit()
    for table in ("segments", "acoustic_samples", "decisions", "events"):
        remaining = repo.conn.execute(
            f"SELECT COUNT(*) AS n FROM {table} WHERE run_id=?", (run_id,)
        ).fetchone()["n"]
        assert remaining == 0, f"{table} 未被级联删除"
    repo.close()


def test_failed_insert_rolls_back_without_poisoning_connection(tmp_path: Path) -> None:
    """事务回滚：违反外键的插入失败后 rollback，连接仍可正常写入。"""
    repo = make_repo(tmp_path)
    with pytest.raises(sqlite3.IntegrityError):
        repo.conn.execute(
            "INSERT INTO events (run_id, ts, level, message) VALUES (?,?,?,?)",
            (99999, "2026-01-01T00:00:00+00:00", "ERROR", "坏数据"),
        )
    repo.conn.rollback()
    run_id = repo.create_run(
        GroutingPlan(run_id="after-rollback", segments=[SegmentConfig(1)]), "simulated"
    )
    repo.log_event(run_id, "INFO", "回滚后仍可写")
    assert repo.get_run(run_id) is not None
    assert repo.conn.execute(
        "SELECT COUNT(*) AS n FROM events WHERE run_id=?", (run_id,)
    ).fetchone()["n"] == 1
    repo.close()


@pytest.mark.parametrize("count", [0, 1, MAX_WAVE_POINTS, MAX_WAVE_POINTS + 5, 1000])
def test_downsample_boundaries(count: int) -> None:
    """降采样边界：空/短/恰好上限/超上限均保留端点且不超过上限。"""
    values = [float(i) for i in range(count)]
    result = DataRepository._downsample(values)
    assert len(result) == min(count, MAX_WAVE_POINTS)
    if count:
        assert result[0] == values[0]
        assert result[-1] == values[-1]


# ---------- 7. 决策引擎降级 ----------

def test_load_model_missing_file_falls_back_to_rules() -> None:
    """模型降级：加载不存在的模型文件后保持 model=None，规则分级仍可用。"""
    engine = DecisionEngine()
    engine.load_model("no_such_dir/definitely_missing_model.pkl")
    assert engine.model is None
    grade = engine.classify(
        AcousticFeatures(velocity_m_s=1600.0, attenuation_db=0.9, rms=0.3)
    )
    assert grade == RockGrade.LOOSE


def test_classify_with_corrupted_model_falls_back() -> None:
    """模型异常降级：注入会抛异常的假模型，classify 应回退规则分级不冒泡。"""
    class BrokenModel:
        def predict(self, _samples):
            raise RuntimeError("模型损坏")

    engine = DecisionEngine()
    engine.model = BrokenModel()
    grade = engine.classify(
        AcousticFeatures(velocity_m_s=2200.0, attenuation_db=0.2, rms=1.0)
    )
    assert grade == RockGrade.STABLE


# ---------- 8. 控制器异常隔离 ----------

def test_observer_exception_is_isolated(tmp_path: Path) -> None:
    """观察者隔离：某个观察者抛异常不得中断闭环，其余观察者仍收到快照。"""
    from host.controller import GroutingController

    config_path = write_qa_config(tmp_path, "observer")
    controller = GroutingController(config_path=config_path)

    def bad_observer(_snapshot):
        raise RuntimeError("GUI 组件异常")

    good_snapshots: List[SystemState] = []

    def good_observer(snapshot):
        good_snapshots.append(snapshot.state)

    controller.add_observer(bad_observer)
    controller.add_observer(good_observer)
    controller.initialize()
    controller.run(max_seconds=12.0)
    assert controller.fsm.state == SystemState.COMPLETED
    assert good_snapshots and good_snapshots[-1] == SystemState.COMPLETED
    controller.repository.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
