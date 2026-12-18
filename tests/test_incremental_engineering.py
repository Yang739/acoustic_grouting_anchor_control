# -*- coding: utf-8 -*-
"""模块职责：增量改造的自测——单位换算、四级分级、标准表映射、TCP 后端与红线守护。

依赖：pytest、comm.frame、config、core、hal；不依赖真实网络与硬件。
作者：寇豆码（Kou，工程师）。
说明：本文件为工程师自测新增，与既有 65 个测试断言完全独立（QA 测试另计）。
"""

from __future__ import annotations

import socket
from typing import Any, Dict, List

import pytest

from comm.frame import FrameCodec, FrameType
from config import load_standard_table
from config.settings import DEFAULT_CONFIG, deep_merge
from core.decision import DEFAULT_RULES, DecisionEngine
from core.models import AcousticFeatures, DecisionResult, RockGrade, SegmentConfig
from core.units import format_pressure_mpa, kpa_to_mpa, mpa_to_kpa
from hal.base import HardwareError, create_hardware
from hal.tcp_hw import TcpHardware


def test_pressure_unit_conversion() -> None:
    """换算：MPa/kPa 双向精确，日志文案保留两位小数。"""
    assert mpa_to_kpa(0.4) == pytest.approx(400.0)
    assert mpa_to_kpa(5.0) == pytest.approx(5000.0)
    assert kpa_to_mpa(400.0) == pytest.approx(0.4)
    assert kpa_to_mpa(5000.0) == pytest.approx(5.0)
    assert format_pressure_mpa(400.0) == "0.40 MPa"
    assert format_pressure_mpa(1800.0) == "1.80 MPa"


def test_new_contract_fields_have_defaults() -> None:
    """契约：SLIGHT 可用且旧枚举值不变；DecisionResult 增量字段带默认值。"""
    assert RockGrade("LOOSE") == RockGrade.LOOSE
    assert [item.value for item in RockGrade][:4] == ["UNKNOWN", "STABLE", "FRACTURE", "LOOSE"]
    assert RockGrade.SLIGHT.value == "SLIGHT"
    result = DecisionResult()
    assert result.pressure_range_mpa == ""
    assert result.grout == ""
    assert result.control_note == ""
    assert result.standard_grade == ""


def test_deep_merge_fills_incremental_config_keys() -> None:
    """配置：旧配置缺键时 deep_merge 自动补齐 pressure/grading/hardware.tcp。"""
    merged = deep_merge(DEFAULT_CONFIG, {"hardware": {"backend": "tcp"}})
    assert merged["hardware"]["backend"] == "tcp"
    assert merged["hardware"]["tcp"]["port"] == 5000
    assert merged["pressure"]["max_pressure_mpa"] == 0.4
    assert merged["grading"]["grade_scheme"] == "legacy"
    assert "criteria" in merged["grading"]


def test_standard_table_load_and_query() -> None:
    """标准表：JSON 四级条目可读，空壳兜底不抛异常。"""
    table = load_standard_table()
    assert set(("STABLE", "SLIGHT", "FRACTURE", "LOOSE", "UNKNOWN")).issubset(table.grade_table)
    loose = table.standard_of(RockGrade.LOOSE)
    assert loose["business_grade"] == "严重破碎/松动"
    assert loose["pressure_range_mpa"]["label"] == "分级高压 3.0~5.0 MPa"
    assert "松动圈" in loose["control_note"]
    assert table.criteria["velocity_fracture_max"] == 1700.0
    assert "SLIGHT" in table.format_table()

    fallback = load_standard_table("config/not_exist_standard_table.json")
    assert fallback.standard_of(RockGrade.STABLE)["business_grade"] == "STABLE"
    assert fallback.criteria["velocity_intact_min"] == 2000.0


def test_standard_four_level_classification() -> None:
    """standard 模式：四个等级各命中一例，判据可被 criteria 覆盖。"""
    engine = DecisionEngine(rules={"grade_scheme": "standard"})
    assert engine.classify(AcousticFeatures(velocity_m_s=2200.0, attenuation_db=0.2)) == RockGrade.STABLE
    assert engine.classify(AcousticFeatures(velocity_m_s=1950.0, attenuation_db=0.5)) == RockGrade.SLIGHT
    assert engine.classify(AcousticFeatures(velocity_m_s=1850.0, attenuation_db=0.35)) == RockGrade.FRACTURE
    assert engine.classify(AcousticFeatures(velocity_m_s=1600.0, attenuation_db=0.9)) == RockGrade.LOOSE
    assert engine.classify(AcousticFeatures(velocity_m_s=0.0, attenuation_db=0.0, rms=0.0)) == RockGrade.UNKNOWN

    overridden = DecisionEngine(
        rules={"grade_scheme": "standard", "criteria": {"velocity_intact_min": 1800.0}}
    )
    assert overridden.classify(
        AcousticFeatures(velocity_m_s=1850.0, attenuation_db=0.35)
    ) == RockGrade.STABLE


def test_redline_default_engine_behavior_unchanged() -> None:
    """红线 R1/R2/R3：无参引擎上限 400、三分类判据与 LOOSE 文案逐字不变。"""
    assert DEFAULT_RULES["max_pressure_kpa"] == 400.0
    engine = DecisionEngine()
    assert engine.rules["max_pressure_kpa"] == 400.0
    assert engine.rules["grade_scheme"] == "legacy"
    assert engine.classify(
        AcousticFeatures(velocity_m_s=1600.0, attenuation_db=0.9)
    ) == RockGrade.LOOSE
    assert engine.classify(
        AcousticFeatures(velocity_m_s=1850.0, attenuation_db=0.35)
    ) == RockGrade.FRACTURE
    assert engine.classify(
        AcousticFeatures(velocity_m_s=2200.0, attenuation_db=0.2)
    ) == RockGrade.STABLE
    result = engine.advise(
        AcousticFeatures(velocity_m_s=1600.0, attenuation_db=0.9),
        RockGrade.LOOSE,
        SegmentConfig(target_pressure_kpa=380.0),
    )
    assert result.pressure_kpa <= 400.0
    assert result.need_more is True
    assert "松动圈" in result.advice


def test_legacy_advice_unchanged_when_table_injected() -> None:
    """灰度兼容：注入标准表但保持 legacy 时，advice 与无参引擎逐字一致。"""
    table = load_standard_table()
    features = AcousticFeatures(velocity_m_s=1600.0, attenuation_db=0.9)
    segment = SegmentConfig(target_pressure_kpa=380.0, grout_type="细水泥")
    plain = DecisionEngine().advise(features, RockGrade.LOOSE, segment)
    injected = DecisionEngine(rules={"standard_table": table.grade_table}).advise(
        features, RockGrade.LOOSE, segment
    )
    assert injected.advice == plain.advice
    assert injected.need_more == plain.need_more
    assert injected.pressure_kpa == plain.pressure_kpa
    assert injected.standard_grade == "严重破碎/松动"


def test_standard_advice_and_result_fields() -> None:
    """standard 模式：四级策略关键词与四个结构化字段均应落到 DecisionResult。"""
    table = load_standard_table()
    engine = DecisionEngine(
        rules={
            "grade_scheme": "standard",
            "standard_table": table.grade_table,
            "criteria": table.criteria,
        }
    )
    segment = SegmentConfig(target_pressure_kpa=1000.0)
    expected = {
        RockGrade.STABLE: "不注浆",
        RockGrade.SLIGHT: "稳压保渗",
        RockGrade.FRACTURE: "串浆",
        RockGrade.LOOSE: "松动圈",
    }
    for grade, keyword in expected.items():
        result = engine.advise(AcousticFeatures(), grade, segment)
        assert keyword in result.advice
        assert result.standard_grade != ""
        assert result.grout != ""
        assert result.pressure_range_mpa != ""
        assert result.control_note != ""
    assert engine.standard_of(RockGrade.SLIGHT)["need_more"] is False
    assert "分级高压 3.0~5.0 MPa" in engine.format_standard_table()


def test_configurable_high_pressure_clamp() -> None:
    """量程：配置注入 5 MPa 后上限抬到 5000 kPa，clamp 逻辑本身不变。"""
    engine = DecisionEngine(rules={"max_pressure_kpa": mpa_to_kpa(5.0)})
    features = AcousticFeatures(velocity_m_s=2200.0, attenuation_db=0.2)
    normal = engine.advise(features, RockGrade.STABLE, SegmentConfig(target_pressure_kpa=4000.0))
    over = engine.advise(features, RockGrade.STABLE, SegmentConfig(target_pressure_kpa=7000.0))
    assert normal.pressure_kpa == pytest.approx(3200.0)  # 4000 × 0.8
    assert over.pressure_kpa == pytest.approx(5000.0)    # 7000 × 0.8 = 5600，clamp 到配置上限


class FakeSocket:
    """测试替身：记录 sendall 内容，并按预置列表逐帧返回 recv 数据。"""

    def __init__(self, responses: List[bytes]) -> None:
        self.responses: List[bytes] = list(responses)
        self.sent: List[bytes] = []
        self.timeout: float = 0.0
        self.closed: bool = False

    def settimeout(self, timeout: float) -> None:
        """用途：记录超时设置。"""
        self.timeout = float(timeout)

    def sendall(self, raw: bytes) -> None:
        """用途：记录发出的字节帧。"""
        self.sent.append(bytes(raw))

    def recv(self, size: int) -> bytes:
        """用途：返回下一帧；无预置数据时返回空字节表示断线。"""
        if not self.responses:
            return b""
        return self.responses.pop(0)

    def close(self) -> None:
        """用途：标记连接已关闭。"""
        self.closed = True


def test_tcp_factory_and_request_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """TCP：工厂装配正确，请求帧与串口语义一致且按 seq 配对。"""
    config: Dict[str, Any] = {
        "hardware": {
            "backend": "tcp",
            "tcp": {"host": "192.168.1.50", "port": 6000, "timeout_s": 3.0, "heartbeat_s": 7.0},
        }
    }
    hardware = create_hardware(config)
    assert isinstance(hardware, TcpHardware)
    assert hardware.host == "192.168.1.50"
    assert hardware.port == 6000
    assert hardware.connected is False

    codec = FrameCodec()
    fake = FakeSocket([codec.encode(FrameType.ACK, {"ok": True}, 1)])
    monkeypatch.setattr(socket, "create_connection", lambda address, timeout=None: fake)
    assert hardware.connect() is True
    assert hardware.set_pump(True, 180.0) is True
    request = codec.decode(fake.sent[0])
    assert request["payload"]["cmd"] == "SET_PUMP"
    assert request["payload"]["pressure_kpa"] == 180.0
    assert request["seq"] == 1
    hardware.disconnect()
    assert hardware.connected is False
    assert fake.closed is True


def test_tcp_sequence_mismatch_raises_hardware_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """TCP 容错：响应序号不匹配时抛 HardwareError；传输层仍在线，由上层转 FAULT。"""
    codec = FrameCodec()
    fake = FakeSocket([codec.encode(FrameType.ACK, {"ok": True}, 99)])
    monkeypatch.setattr(socket, "create_connection", lambda address, timeout=None: fake)
    hardware = TcpHardware()
    hardware.connect()
    with pytest.raises(HardwareError):
        hardware.set_valve(1, True)
    assert hardware.connected is True  # 协议错序不等于传输断线，断线由 _recv_frame 标记


if __name__ == "__main__":  # 便于学生直接 python tests/test_incremental_engineering.py
    raise SystemExit(pytest.main([__file__]))
