# -*- coding: utf-8 -*-
"""模块职责：仿真硬件行为、后端工厂与 JSON 帧编解码的单元测试。

依赖：pytest、hal、comm、core.models（仅数据类）。
作者：寇豆码（Kou，工程师）。
"""

from __future__ import annotations

import json
import math

import pytest

from comm.frame import MAX_FRAME_BYTES, FrameCodec, FrameType, utc_timestamp
from core.models import Command, CommandType
from hal.base import HardwareABC, HardwareError, create_hardware
from hal.serial_hw import SerialHardware
from hal.simulated import SimulatedHardware


def simulated_config() -> dict:
    """用途：构造短填充时间的仿真配置，便于快速单测。"""
    return {
        "hardware": {"backend": "simulated", "serial": {"port": "COM9", "baudrate": 9600, "timeout_s": 0.1}},
        "simulation": {
            "seed": 42,
            "sample_rate_hz": 10000,
            "fill_seconds": 2.0,
            "base_velocity_m_s": 1800.0,
            "noise_amplitude": 0.01,
        },
    }


def test_factory_switch_backend() -> None:
    """工厂：按配置切换 simulated / serial，未知后端抛 HardwareError。"""
    simulated = create_hardware(simulated_config())
    assert isinstance(simulated, SimulatedHardware)
    assert isinstance(simulated, HardwareABC)

    serial_config = simulated_config()
    serial_config["hardware"]["backend"] = "serial"
    serial = create_hardware(serial_config)
    assert isinstance(serial, SerialHardware)
    assert serial.port == "COM9"
    assert serial.baudrate == 9600
    assert serial.connected is False  # 未 connect() 不应打开串口

    bad_config = simulated_config()
    bad_config["hardware"]["backend"] = "unknown"
    with pytest.raises(HardwareError):
        create_hardware(bad_config)


def test_simulated_hardware_state_flow() -> None:
    """仿真硬件：连接、对位、开阀、开泵、压力与状态快照。"""
    hardware = create_hardware(simulated_config())
    assert hardware.connect() is True
    assert hardware.connected is True

    assert hardware.move_motor_to(300.0) is True
    assert hardware.set_valve(1, True) is True
    assert hardware.set_pump(True, 180.0) is True
    status = hardware.get_status()
    assert status.connected is True
    assert status.motor_position_mm == 300.0
    assert status.valves[1] is True
    assert status.pump_on is True
    assert status.pressure_kpa == 180.0
    assert status.timestamp != ""

    assert hardware.read_pressure() == 180.0
    hardware.set_pump(False)
    assert hardware.read_pressure() == 0.0
    hardware.disconnect()
    assert hardware.connected is False


def test_simulated_hardware_deterministic_and_fill_growth() -> None:
    """确定性：相同种子产生相同波形；填充度增长使幅值放大、衰减减弱。"""
    first = SimulatedHardware(config=simulated_config(), seed=42)
    second = SimulatedHardware(config=simulated_config(), seed=42)
    for hardware in (first, second):
        hardware.connect()
        hardware.set_valve(1, True)
        hardware.set_pump(True, 180.0)

    sample_a = first.sample_acoustic(0.1, 10000)
    sample_b = second.sample_acoustic(0.1, 10000)
    assert sample_a.samples == sample_b.samples
    assert sample_a.sample_rate_hz == 10000.0
    assert sample_a.segment_id == 1
    assert sample_a.timestamp != ""

    early_peak = max(abs(value) for value in sample_a.samples)
    first._advance_fill(1.0)  # 推进填充度，模拟持续注浆
    late_sample = first.sample_acoustic(0.1, 10000)
    late_peak = max(abs(value) for value in late_sample.samples)
    assert first.fill_ratio > 0.0
    assert late_peak >= early_peak


def test_new_segment_resets_fill() -> None:
    """打开新段阀门时填充度归零，保证每段从"未达标"开始。"""
    hardware = SimulatedHardware(config=simulated_config(), seed=42)
    hardware.connect()
    hardware.set_valve(1, True)
    hardware.set_pump(True, 180.0)
    hardware._advance_fill(1.0)
    assert hardware.fill_ratio > 0.0
    hardware.set_valve(2, True)
    assert hardware.fill_ratio == 0.0


def test_frame_encode_decode_roundtrip() -> None:
    """帧编解码：结构、序号、ISO 时间戳与中文 payload 均正确往返。"""
    codec = FrameCodec()
    payload = {"cmd": "SET_VALVE", "segment_id": 2, "open": True, "说明": "开阀"}
    raw = codec.encode(FrameType.COMMAND, payload, 12)
    assert raw.endswith(b"\n")
    frame = codec.decode(raw)
    assert frame["type"] == "COMMAND"
    assert frame["seq"] == 12
    assert "T" in frame["ts"] and "+00:00" in frame["ts"]
    assert frame["payload"]["cmd"] == "SET_VALVE"
    assert frame["payload"]["说明"] == "开阀"
    assert codec.decoded_ok == 1


def test_frame_codec_skips_bad_frames_silently() -> None:
    """容错：空行/坏 JSON/超长帧静默跳过并计数，不抛异常。"""
    codec = FrameCodec()
    assert codec.decode(b"") == {}
    assert codec.skipped_empty >= 1

    assert codec.decode(b"{not json}\n") == {}
    assert codec.skipped_bad_json >= 1

    assert codec.decode(b"x" * (MAX_FRAME_BYTES + 100)) == {}
    assert codec.skipped_too_long >= 1

    good = codec.encode(FrameType.HEARTBEAT, {}, 1)
    mixed = b"\n{bad}\n" + b"z" * (MAX_FRAME_BYTES + 1) + b"\n" + good
    frame = codec.decode(mixed)
    assert frame["type"] == "HEARTBEAT"
    assert codec.skipped_total >= 3


def test_frame_command_and_parse_command() -> None:
    """指令帧：Command 与 COMMAND 帧双向转换，cmd 字符串与 .ino 一致。"""
    codec = FrameCodec()
    command = Command(type=CommandType.SET_PUMP, params={"on": True, "pressure_kpa": 220})
    raw = codec.frame_command(command, 7)
    frame = codec.decode(raw)
    assert frame["payload"]["cmd"] == "SET_PUMP"
    parsed = codec.parse_command(raw)
    assert parsed.type == CommandType.SET_PUMP
    assert parsed.params["pressure_kpa"] == 220
    with pytest.raises(ValueError):
        codec.parse_command(b'{"type":"COMMAND","seq":1,"ts":"x","payload":{"cmd":"NOPE"}}\n')


def test_utc_timestamp_format() -> None:
    """时间戳工具：ISO 8601 UTC 且可被 fromisoformat 解析。"""
    from datetime import datetime

    stamp = utc_timestamp()
    assert "+00:00" in stamp
    parsed = datetime.fromisoformat(stamp)
    assert parsed.tzinfo is not None
    assert math.isfinite(parsed.timestamp())


if __name__ == "__main__":  # 便于学生直接 python tests/test_hal_comm.py
    raise SystemExit(pytest.main([__file__]))
