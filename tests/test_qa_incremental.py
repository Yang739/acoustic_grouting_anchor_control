# -*- coding: utf-8 -*-
"""模块职责：QA 独立增量回归测试——用边界/异常输入证伪，不盲信工程师自测结论。

覆盖：standard 四级判据边界、标准表损坏兜底、单位换算边界、TCP 帧容错与断线、
backend 别名、deep_merge 补键、legacy/standard 双模式一致性、压力注入隔离、R6 依赖方向。
作者：严过关（Yan，QA）。依赖 pytest；不依赖真实网络与硬件。
"""

from __future__ import annotations

import ast
import json
import socket
from pathlib import Path
from typing import Any, Dict, List

import pytest

from comm.frame import MAX_FRAME_BYTES, MAX_WAVEFORM_FRAME_BYTES, FrameCodec, FrameType
from config import load_standard_table
from config.settings import DEFAULT_CONFIG, deep_merge
from config.standard_table import DEFAULT_CRITERIA, StandardTable
from core.decision import DEFAULT_RULES, DecisionEngine
from core.models import AcousticFeatures, DecisionResult, RockGrade, SegmentConfig
from core.units import format_pressure_mpa, kpa_to_mpa, mpa_to_kpa
from hal.base import HardwareError, create_hardware
from hal.serial_hw import SerialHardware
from hal.simulated import SimulatedHardware
from hal.tcp_hw import TcpHardware


# ============================================================
# A. standard 四级判据边界（工程师只测了每级一个 happy path）
# ============================================================

def _standard_engine(criteria: Dict[str, Any] | None = None) -> DecisionEngine:
    """工厂：构造 standard 模式引擎，可注入判据覆盖。"""
    rules: Dict[str, Any] = {"grade_scheme": "standard"}
    if criteria:
        rules["criteria"] = criteria
    return DecisionEngine(rules=rules)


def _feat(velocity: float, attenuation: float, rms: float = 1.0) -> AcousticFeatures:
    """工厂：构造带非零 rms 的声波特征（避免误触 UNKNOWN 分支）。"""
    return AcousticFeatures(rms=rms, velocity_m_s=velocity, attenuation_db=attenuation)


def test_standard_boundary_stable_inclusive() -> None:
    """边界：STABLE 阈值为闭区间 >=2000 且 <=0.4，等号命中；差一点落 SLIGHT。"""
    engine = _standard_engine()
    # Arrange / Act / Assert：等号两端
    assert engine.classify(_feat(2000.0, 0.4)) == RockGrade.STABLE
    assert engine.classify(_feat(1999.9, 0.4)) == RockGrade.SLIGHT


def test_standard_boundary_slight_inclusive() -> None:
    """边界：SLIGHT 为 [1900,2000) 且衰减 <=0.6；下界等号命中，越界落 FRACTURE。"""
    engine = _standard_engine()
    assert engine.classify(_feat(1900.0, 0.6)) == RockGrade.SLIGHT
    assert engine.classify(_feat(1899.9, 0.6)) == RockGrade.FRACTURE


def test_standard_boundary_loose_conditions() -> None:
    """边界：LOOSE 为 velocity<1700 或 attenuation>1.2，等号处不命中（落 FRACTURE）。"""
    engine = _standard_engine()
    assert engine.classify(_feat(1699.9, 0.2)) == RockGrade.LOOSE
    assert engine.classify(_feat(1700.0, 1.2)) == RockGrade.FRACTURE
    assert engine.classify(_feat(1700.0, 1.2001)) == RockGrade.LOOSE


def test_standard_unknown_requires_both_zero() -> None:
    """边界：UNKNOWN 要求 velocity<=0 且 rms<=0；仅 velocity=0 但 rms>0 不算 UNKNOWN。"""
    engine = _standard_engine()
    assert engine.classify(AcousticFeatures(velocity_m_s=0.0, attenuation_db=0.0, rms=0.0)) == RockGrade.UNKNOWN
    assert engine.classify(AcousticFeatures(velocity_m_s=0.0, attenuation_db=0.5, rms=1.0)) == RockGrade.LOOSE


def test_standard_redline_samples_in_standard_mode() -> None:
    """红线 R2/R3：standard 模式对三个红线样本归属仍正确，LOOSE 文案含松动圈。"""
    engine = _standard_engine()
    assert engine.classify(_feat(1600.0, 0.9)) == RockGrade.LOOSE
    assert engine.classify(_feat(1850.0, 0.35)) == RockGrade.FRACTURE
    assert engine.classify(_feat(2200.0, 0.2)) == RockGrade.STABLE
    table = load_standard_table()
    rich = DecisionEngine(rules={
        "grade_scheme": "standard",
        "standard_table": table.grade_table,
        "criteria": table.criteria,
    })
    result = rich.advise(_feat(1600.0, 0.9), RockGrade.LOOSE, SegmentConfig(target_pressure_kpa=380.0))
    assert "松动圈" in result.advice
    assert result.need_more is True


def test_standard_criteria_dirty_values_fall_back() -> None:
    """容错：criteria 注入非法值（None/字符串）时逐键回退内置占位值，不中断分级。"""
    engine = _standard_engine(criteria={
        "velocity_intact_min": None,
        "velocity_slight_min": "not-a-number",
        "attenuation_severe_min": 1.2,
    })
    assert engine.classify(_feat(2200.0, 0.2)) == RockGrade.STABLE  # 回退 2000/0.4
    assert engine.classify(_feat(1950.0, 0.5)) == RockGrade.SLIGHT  # 回退 1900/0.6


# ============================================================
# B. 标准表损坏兜底（工程师只测了"文件不存在"）
# ============================================================

def test_standard_table_corrupted_json_falls_back(tmp_path: Path) -> None:
    """兜底：JSON 语法损坏时回退空壳表，不抛异常，判据与五等级键齐全。"""
    bad = tmp_path / "broken.json"
    bad.write_text("{ this is not valid json", encoding="utf-8")
    table = load_standard_table(str(bad))
    assert set(table.grade_table.keys()) >= {"STABLE", "SLIGHT", "FRACTURE", "LOOSE", "UNKNOWN"}
    assert table.criteria == DEFAULT_CRITERIA
    assert table.standard_of(RockGrade.LOOSE)["business_grade"] == "LOOSE"
    assert "判据阈值" in table.format_table()


def test_standard_table_non_dict_json_falls_back(tmp_path: Path) -> None:
    """兜底：顶层为 JSON 数组（非对象）时同样回退，不抛异常。"""
    bad = tmp_path / "array.json"
    bad.write_text("[1,2,3]", encoding="utf-8")
    table = load_standard_table(str(bad))
    assert table.data["version"] == "fallback"
    assert table.criteria["velocity_intact_min"] == 2000.0


def test_standard_table_partial_keys_tolerated() -> None:
    """容错：缺 criteria 时用默认判据；缺 grade_table 时查询返回空条目不抛异常。"""
    table = StandardTable({"version": "1.0", "grade_table": {"STABLE": {"business_grade": "完整"}}})
    assert table.criteria == DEFAULT_CRITERIA
    assert table.standard_of(RockGrade.STABLE)["business_grade"] == "完整"
    assert table.standard_of(RockGrade.LOOSE)["business_grade"] == ""  # 空条目兜底
    assert isinstance(table.standard_of("NOT_A_GRADE"), dict)


def test_standard_table_defensive_copy_of_source() -> None:
    """隔离：构造后修改源 dict 不得污染 StandardTable 内部数据（深拷贝契约）。"""
    source: Dict[str, Any] = {
        "version": "1.0",
        "grade_table": {"STABLE": {"business_grade": "完整", "pressure_range_mpa": {"label": "0 MPa"}}},
        "criteria": {"velocity_intact_min": 2000.0},
    }
    table = StandardTable(source)
    source["grade_table"]["STABLE"]["business_grade"] = "被外部篡改"
    source["criteria"]["velocity_intact_min"] = 999.0
    assert table.grade_table["STABLE"]["business_grade"] == "完整"
    assert table.criteria["velocity_intact_min"] == 2000.0


def test_standard_table_valid_absolute_path(tmp_path: Path) -> None:
    """正常：绝对路径的合法 JSON 可被正确加载并查询。"""
    payload = {
        "version": "9.9",
        "grade_table": {"SLIGHT": {"business_grade": "轻微损伤", "need_more": False}},
        "criteria": {"velocity_intact_min": 2100.0},
    }
    good = tmp_path / "std.json"
    good.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    table = load_standard_table(str(good))
    assert table.data["version"] == "9.9"
    assert table.standard_of(RockGrade.SLIGHT)["business_grade"] == "轻微损伤"
    assert table.criteria["velocity_intact_min"] == 2100.0


# ============================================================
# C. 单位换算边界（工程师只测了 0.4/5.0/400/5000）
# ============================================================

def test_unit_conversion_zero_negative_and_small() -> None:
    """边界：零、负数、小于 round 精度的值按纯换算处理（不做 clamp）。"""
    assert mpa_to_kpa(0.0) == 0.0
    assert mpa_to_kpa(-1.0) == -1000.0
    assert kpa_to_mpa(0.0) == 0.0
    assert kpa_to_mpa(-500.0) == -0.5
    assert mpa_to_kpa(0.0000001) == 0.0001  # round(0.0001, 6)
    assert kpa_to_mpa(0.0000001) == 0.0    # round(1e-10, 6) = 0.0


def test_unit_conversion_roundtrip_and_format() -> None:
    """往返：kpa_to_mpa(mpa_to_kpa(x)) 精确还原；格式化保留两位小数。"""
    for x in (0.4, 1.5, 5.0, 0.25, 3.75):
        assert kpa_to_mpa(mpa_to_kpa(x)) == pytest.approx(x, abs=1e-6)
    assert format_pressure_mpa(0.0) == "0.00 MPa"
    assert format_pressure_mpa(5000.0) == "5.00 MPa"
    assert format_pressure_mpa(1500.0) == "1.50 MPa"


# ============================================================
# D. TCP 帧容错与断线异常（工程师只测了正常往返与 seq 错配）
# ============================================================

class _FakeSocket:
    """测试替身：记录 sendall，按预置块逐次返回 recv 数据。"""

    def __init__(self, chunks: List[bytes]) -> None:
        self.chunks: List[bytes] = list(chunks)
        self.sent: List[bytes] = []
        self.timeout: float = 0.0
        self.closed: bool = False

    def settimeout(self, timeout: float) -> None:
        """记录超时。"""
        self.timeout = float(timeout)

    def sendall(self, raw: bytes) -> None:
        """记录发出的帧。"""
        self.sent.append(bytes(raw))

    def recv(self, size: int) -> bytes:
        """返回下一块；耗尽时返回空字节表示断线。"""
        return self.chunks.pop(0) if self.chunks else b""

    def close(self) -> None:
        """标记关闭。"""
        self.closed = True


def _raw_frame(type_value: Any, seq: Any, payload: Any) -> bytes:
    """手工构造 JSON+LF 帧，便于注入 codec.encode 无法产生的非法字段。"""
    frame = {"type": type_value, "seq": seq, "ts": "2020-01-01T00:00:00+00:00", "payload": payload}
    return (json.dumps(frame, ensure_ascii=False) + "\n").encode("utf-8")


def _connected(hw: TcpHardware, fake: _FakeSocket, monkeypatch: pytest.MonkeyPatch) -> None:
    """辅助：把 socket.create_connection 换成假对象并完成连接。"""
    monkeypatch.setattr(socket, "create_connection", lambda address, timeout=None: fake)
    assert hw.connect() is True


def test_tcp_error_frame_raises_with_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    """容错：下位机 ERROR 帧携带 reason 时抛 HardwareError 且含原因。"""
    fake = _FakeSocket([_raw_frame("ERROR", 1, {"reason": "压力超限"})])
    hw = TcpHardware()
    _connected(hw, fake, monkeypatch)
    with pytest.raises(HardwareError, match="压力超限"):
        hw.set_pump(True, 100.0)


def test_tcp_disconnect_on_empty_recv(monkeypatch: pytest.MonkeyPatch) -> None:
    """断线：recv 返回空字节表示对端关闭，抛 HardwareError 且标记未连接。"""
    fake = _FakeSocket([b""])
    hw = TcpHardware()
    _connected(hw, fake, monkeypatch)
    with pytest.raises(HardwareError, match="断开"):
        hw.set_pump(True, 100.0)
    assert hw.connected is False


def test_tcp_empty_line_then_valid_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """容错：响应中前导空行被静默跳过，后续合法帧仍能配对成功。"""
    codec = FrameCodec()
    fake = _FakeSocket([b"\n" + codec.encode(FrameType.ACK, {"ok": True}, 1)])
    hw = TcpHardware()
    _connected(hw, fake, monkeypatch)
    assert hw.set_pump(True, 100.0) is True


def test_tcp_oversized_frame_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """容错：超过波形帧上限且无换行符的响应帧抛 HardwareError。"""
    fake = _FakeSocket([b"x" * (MAX_WAVEFORM_FRAME_BYTES + 100)])
    hw = TcpHardware()
    _connected(hw, fake, monkeypatch)
    with pytest.raises(HardwareError, match="超过"):
        hw.set_pump(True, 100.0)


def test_tcp_oversized_control_frame_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """容错：超过 8 KB 控制帧上限且不是波形帧的响应帧抛 HardwareError。"""
    fake = _FakeSocket([b"x" * (MAX_FRAME_BYTES + 100) + b"\n"])
    hw = TcpHardware()
    _connected(hw, fake, monkeypatch)
    with pytest.raises(HardwareError, match="超过"):
        hw.set_pump(True, 100.0)


def test_tcp_large_waveform_frame_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    """波形帧：样本数组超过 8 KB 控制帧上限时仍能正常接收并解析。"""
    samples = [round(-0.06241313 * (index % 97), 4) for index in range(1500)]
    frame = _raw_frame("SCAN_DATA", 1, {"segment_id": 1, "sample_rate_hz": 10000, "samples": samples})
    assert len(frame) > MAX_FRAME_BYTES
    fake = _FakeSocket([frame])
    hw = TcpHardware()
    _connected(hw, fake, monkeypatch)
    sample = hw.sample_acoustic(0.1, 10000)
    assert len(sample.samples) == 1500
    assert sample.segment_id == 1


def test_tcp_invalid_seq_value_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """容错：响应帧 seq 非数值时抛"序号无效"，不冒泡 ValueError。"""
    fake = _FakeSocket([_raw_frame("ACK", "abc", {"ok": True})])
    hw = TcpHardware()
    _connected(hw, fake, monkeypatch)
    with pytest.raises(HardwareError, match="序号无效"):
        hw.set_pump(True, 100.0)


def test_tcp_non_dict_payload_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """容错：响应帧 payload 非对象时抛 HardwareError。"""
    fake = _FakeSocket([_raw_frame("ACK", 1, "not-a-dict")])
    hw = TcpHardware()
    _connected(hw, fake, monkeypatch)
    with pytest.raises(HardwareError, match="payload 不是对象"):
        hw.set_pump(True, 100.0)


def test_tcp_connect_failure_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """连接失败：create_connection 抛 OSError 时包装为 HardwareError，保持未连接。"""
    def boom(address: Any, timeout: Any = None) -> Any:
        raise OSError("connection refused")

    monkeypatch.setattr(socket, "create_connection", boom)
    hw = TcpHardware()
    with pytest.raises(HardwareError, match="连接 TCP"):
        hw.connect()
    assert hw.connected is False


def test_tcp_no_newline_multichunk_accumulates(monkeypatch: pytest.MonkeyPatch) -> None:
    """正常：一个跨多个 recv 块的帧能正确累积后解析（SCAN_DATA 长帧场景）。"""
    codec = FrameCodec()
    raw = codec.encode(FrameType.ACK, {"ok": True}, 1)
    cut = len(raw) // 2
    fake = _FakeSocket([raw[:cut], raw[cut:]])
    hw = TcpHardware()
    _connected(hw, fake, monkeypatch)
    assert hw.set_pump(True, 100.0) is True


# ============================================================
# E. backend 别名与工厂回归
# ============================================================

@pytest.mark.parametrize("backend", ["tcp", "ethernet", "net", " TCP ", "Tcp"])
def test_backend_aliases_build_tcp(backend: str) -> None:
    """别名：tcp/ethernet/net（含大小写与空白）均装配 TcpHardware。"""
    hw = create_hardware({"hardware": {"backend": backend}})
    assert isinstance(hw, TcpHardware)
    assert hw.connected is False


def test_legacy_backends_still_work() -> None:
    """回归：simulated/sim 与 serial/uart 别名仍装配正确类型。"""
    assert isinstance(create_hardware({"hardware": {"backend": "simulated"}}), SimulatedHardware)
    assert isinstance(create_hardware({"hardware": {"backend": "sim"}}), SimulatedHardware)
    assert isinstance(create_hardware({"hardware": {"backend": "serial"}}), SerialHardware)
    assert isinstance(create_hardware({"hardware": {"backend": "uart"}}), SerialHardware)


def test_unknown_backend_still_raises() -> None:
    """回归：未知后端仍抛 HardwareError，且提示包含 tcp 选项。"""
    with pytest.raises(HardwareError, match="tcp"):
        create_hardware({"hardware": {"backend": "lora"}})


# ============================================================
# F. 配置 deep_merge 补齐新键
# ============================================================

def test_deep_merge_fills_all_new_keys_and_preserves_override() -> None:
    """配置：旧配置只写部分键时，pressure/grading/hardware.tcp 被补齐且覆盖生效。"""
    old_style = {"simulation": {"seed": 7}, "hardware": {"backend": "tcp"}}
    merged = deep_merge(DEFAULT_CONFIG, old_style)
    assert merged["simulation"]["seed"] == 7
    assert merged["simulation"]["sample_rate_hz"] == 10000  # 未覆盖仍保留
    assert merged["hardware"]["backend"] == "tcp"
    assert merged["hardware"]["tcp"]["port"] == 5000
    assert merged["pressure"]["max_pressure_mpa"] == 0.4
    assert merged["grading"]["grade_scheme"] == "legacy"
    assert "criteria" in merged["grading"] and "standard_table_path" in merged["grading"]


def test_deep_merge_does_not_mutate_defaults() -> None:
    """隔离：deep_merge 不得修改 DEFAULT_CONFIG（防止测试间串味）。"""
    before = json.dumps(DEFAULT_CONFIG, sort_keys=True, ensure_ascii=False)
    deep_merge(DEFAULT_CONFIG, {"pressure": {"max_pressure_mpa": 5.0}, "grading": {"grade_scheme": "standard"}})
    after = json.dumps(DEFAULT_CONFIG, sort_keys=True, ensure_ascii=False)
    assert before == after
    assert DEFAULT_CONFIG["pressure"]["max_pressure_mpa"] == 0.4
    assert DEFAULT_CONFIG["grading"]["grade_scheme"] == "legacy"


# ============================================================
# G. legacy / standard 双模式一致性
# ============================================================

def test_legacy_advice_is_byte_identical() -> None:
    """红线 R3：无参引擎 legacy 的 LOOSE advice 逐字等于基线，need_more=True。"""
    engine = DecisionEngine()
    result = engine.advise(
        _feat(1600.0, 0.9),
        RockGrade.LOOSE,
        SegmentConfig(target_pressure_kpa=380.0),
    )
    expected = "松动圈：岩体破碎、波速低衰减大，建议提高压力并采用先微后宏的分段注浆。"
    assert result.advice == expected
    assert result.need_more is True
    assert result.pressure_kpa == pytest.approx(400.0)  # 380×1.2=456 clamp 到 400


def test_pressure_clamp_identical_across_schemes() -> None:
    """一致性：standard 模式不改变 pressure_kpa 的 clamp 逻辑，仅文案/字段不同。"""
    segment = SegmentConfig(target_pressure_kpa=380.0)
    features = _feat(1600.0, 0.9)
    table = load_standard_table()
    plain = DecisionEngine().advise(features, RockGrade.LOOSE, segment)
    rich = DecisionEngine(rules={
        "grade_scheme": "standard",
        "standard_table": table.grade_table,
        "criteria": table.criteria,
    }).advise(features, RockGrade.LOOSE, segment)
    assert rich.pressure_kpa == plain.pressure_kpa == pytest.approx(400.0)
    assert rich.advice != plain.advice  # 文案被标准表增强
    assert rich.standard_grade == "严重破碎/松动"


def test_need_more_from_table_in_standard_mode() -> None:
    """一致性：standard 模式 need_more 取标准表（SLIGHT=False, FRACTURE/LOOSE=True）。"""
    table = load_standard_table()
    engine = DecisionEngine(rules={
        "grade_scheme": "standard",
        "standard_table": table.grade_table,
        "criteria": table.criteria,
    })
    segment = SegmentConfig(target_pressure_kpa=1000.0)
    assert engine.advise(_feat(1950.0, 0.5), RockGrade.SLIGHT, segment).need_more is False
    assert engine.advise(_feat(1850.0, 0.35), RockGrade.FRACTURE, segment).need_more is True
    assert engine.advise(_feat(1600.0, 0.9), RockGrade.LOOSE, segment).need_more is True


def test_decision_result_new_fields_have_defaults() -> None:
    """契约：DecisionResult 四个新字段带默认值，旧位置参数构造仍可用（R5）。"""
    result = DecisionResult(RockGrade.STABLE, "x", 100.0, False, "")
    assert (result.pressure_range_mpa, result.grout, result.control_note, result.standard_grade) == ("", "", "", "")


# ============================================================
# H. 压力量程注入不污染默认
# ============================================================

def test_high_pressure_injection_isolated_from_default() -> None:
    """红线 R1：注入 5000 kPa 只影响本引擎，无参引擎与 DEFAULT_RULES 仍为 400。"""
    high = DecisionEngine(rules={"max_pressure_kpa": mpa_to_kpa(5.0)})
    plain = DecisionEngine()
    assert high.rules["max_pressure_kpa"] == 5000.0
    assert plain.rules["max_pressure_kpa"] == 400.0
    assert DEFAULT_RULES["max_pressure_kpa"] == 400.0


def test_pressure_factor_injection_merges_without_losing_defaults() -> None:
    """配置注入：pressure_factor 部分覆盖时保留其余等级系数，且不污染 DEFAULT_RULES。"""
    engine = DecisionEngine(rules={"pressure_factor": {"LOOSE": 2.0}})
    assert engine.rules["pressure_factor"]["LOOSE"] == 2.0
    assert engine.rules["pressure_factor"]["STABLE"] == 0.8
    assert engine.rules["pressure_factor"]["SLIGHT"] == 0.6
    assert DEFAULT_RULES["pressure_factor"]["LOOSE"] == 1.2


# ============================================================
# I. R6 依赖方向静态核验
# ============================================================

def test_core_has_no_outer_layer_imports() -> None:
    """红线 R6：core/*.py 的 import 不得指向 hal/comm/data/host/config。"""
    core_dir = Path(__file__).resolve().parents[1] / "core"
    forbidden = {"hal", "comm", "data", "host", "config"}
    violations: List[str] = []
    for py in sorted(core_dir.glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: List[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for name in names:
                top = name.split(".")[0]
                if top in forbidden:
                    violations.append(f"{py.name}: {name}")
    assert not violations, f"core 层出现越层依赖：{violations}"


def test_units_module_is_pure() -> None:
    """R6：core/units.py 除 __future__ 外不 import 任何模块（纯换算）。"""
    units_path = Path(__file__).resolve().parents[1] / "core" / "units.py"
    tree = ast.parse(units_path.read_text(encoding="utf-8"))
    imported: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    assert all(name == "__future__" for name in imported), f"units.py 非纯模块：{imported}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
