# -*- coding: utf-8 -*-
"""模块职责：真机串口后端（P1 预留），用 pyserial + FrameCodec 与下位机 .ino 通信。

依赖：hal.base、comm.frame；pyserial 在 connect() 内延迟导入，无串口/无库环境可安全 import 本模块。
作者：寇豆码（Kou，工程师）。
关键约定：
    1. 对外语义与 SimulatedHardware 完全一致，上层 GroutingController 零改动；
    2. 每个请求使用递增 seq，响应帧 seq 不匹配时抛 HardwareError；
    3. cmd 字符串与 firmware/grouting_anchor_controller.ino 保持一致，无需翻译表；
    4. HAL 只透传数据，不实现任何声波/决策算法。
"""

from __future__ import annotations

from typing import Any, Dict, TYPE_CHECKING

from comm.frame import FrameCodec, FrameType
from .base import HardwareABC, HardwareError, new_acoustic_sample, new_hardware_status

if TYPE_CHECKING:  # 仅类型提示，避免模块级 import core
    from core.models import AcousticSample, HardwareStatus


class SerialHardware(HardwareABC):
    """串口硬件：通过 JSON 帧请求-响应驱动真实下位机（需硬件同学对接）。"""

    def __init__(self, port: str = "COM3", baudrate: int = 115200, timeout: float = 1.0) -> None:
        """用途：构造串口后端；此时不打开串口，connect() 才真正建立连接。"""
        self.port: str = str(port)
        self.baudrate: int = int(baudrate)
        self.timeout: float = float(timeout)
        self.serial: Any = None
        self.codec: FrameCodec = FrameCodec()
        self.seq: int = 0
        self.connected: bool = False

    def connect(self) -> bool:
        """用途：延迟导入 pyserial 并打开串口；失败时抛 HardwareError 交由控制器转 FAULT。"""
        try:
            import serial  # type: ignore[import-not-found]
        except ImportError as exc:
            raise HardwareError("未安装 pyserial，无法使用 serial 后端：pip install pyserial") from exc
        try:
            self.serial = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=self.timeout,
            )
            self.connected = bool(self.serial.is_open)
        except Exception as exc:  # pyserial 异常类型较多，统一包装
            raise HardwareError(f"打开串口 {self.port} 失败：{exc}") from exc
        return self.connected

    def disconnect(self) -> None:
        """用途：关闭串口并断开连接。"""
        if self.serial is not None:
            try:
                self.serial.close()
            except Exception as exc:  # 关闭失败不应影响主流程
                raise HardwareError(f"关闭串口失败：{exc}") from exc
            finally:
                self.serial = None
        self.connected = False

    def _request(self, frame_type: FrameType, payload: Dict[str, Any]) -> Dict[str, Any]:
        """用途：发送一帧 COMMAND/STATUS/SCAN_DATA 请求并校验同序号响应，返回 payload。"""
        if not self.connected or self.serial is None:
            raise HardwareError("串口未连接，无法收发帧")
        self.seq += 1
        sequence = self.seq
        raw = self.codec.encode(frame_type, payload, sequence)
        try:
            self.serial.write(raw)
            response = self.serial.readline()
        except Exception as exc:
            raise HardwareError(f"串口读写失败：{exc}") from exc
        frame = self.codec.decode(response)
        if not frame:
            raise HardwareError("未收到有效响应帧")
        try:
            response_seq = int(frame.get("seq", -1))
        except (TypeError, ValueError) as exc:
            raise HardwareError("响应帧序号无效") from exc
        if response_seq != sequence:
            raise HardwareError(f"响应帧序号不匹配：期望 {sequence}，实际 {response_seq}")
        frame_payload = frame.get("payload")
        if not isinstance(frame_payload, dict):
            raise HardwareError("响应帧 payload 不是对象")
        return frame_payload

    def get_status(self) -> "HardwareStatus":
        """用途：向下位机请求 STATUS 帧并转换为 HardwareStatus。"""
        payload = self._request(FrameType.STATUS, {"cmd": "GET_STATUS"})
        from core.models import utc_now_iso  # 局部导入：仅时间工具

        raw_valves = payload.get("valves", {}) or {}
        valves: Dict[int, bool] = {}
        if isinstance(raw_valves, dict):
            for key, value in raw_valves.items():
                try:
                    valves[int(key)] = bool(value)
                except (TypeError, ValueError):
                    continue
        return new_hardware_status(
            connected=self.connected,
            motor_position_mm=float(payload.get("motor_position_mm", 0.0)),
            valves=valves,
            pump_on=bool(payload.get("pump_on", False)),
            pressure_kpa=float(payload.get("pressure_kpa", 0.0)),
            timestamp=str(payload.get("ts", utc_now_iso())),
        )

    def move_motor_to(self, position_mm: float) -> bool:
        """用途：下发 MOVE_MOTOR 指令，返回下位机确认结果。"""
        payload = self._request(
            FrameType.COMMAND,
            {"cmd": "MOVE_MOTOR", "position_mm": float(position_mm)},
        )
        return bool(payload.get("ok", False))

    def set_valve(self, segment_id: int, open_flag: bool) -> bool:
        """用途：下发 SET_VALVE 指令，返回下位机确认结果。"""
        payload = self._request(
            FrameType.COMMAND,
            {"cmd": "SET_VALVE", "segment_id": int(segment_id), "open": bool(open_flag)},
        )
        return bool(payload.get("ok", False))

    def set_pump(self, on_flag: bool, pressure_kpa: float = 0.0) -> bool:
        """用途：下发 SET_PUMP 指令，返回下位机确认结果。"""
        payload = self._request(
            FrameType.COMMAND,
            {
                "cmd": "SET_PUMP",
                "on": bool(on_flag),
                "pressure_kpa": float(pressure_kpa),
            },
        )
        return bool(payload.get("ok", False))

    def sample_acoustic(self, duration_s: float, sample_rate_hz: float) -> "AcousticSample":
        """用途：下发 SAMPLE_ACOUSTIC 请求，接收 SCAN_DATA 波形帧。"""
        payload = self._request(
            FrameType.SCAN_DATA,
            {
                "cmd": "SAMPLE_ACOUSTIC",
                "duration_s": float(duration_s),
                "sample_rate_hz": float(sample_rate_hz),
            },
        )
        from core.models import utc_now_iso  # 局部导入：仅时间工具

        samples = payload.get("samples", [])
        if not isinstance(samples, list):
            raise HardwareError("SCAN_DATA 帧的 samples 不是数组")
        return new_acoustic_sample(
            segment_id=int(payload.get("segment_id", 0)),
            sample_rate_hz=float(payload.get("sample_rate_hz", sample_rate_hz)),
            samples=[float(value) for value in samples],
            timestamp=str(payload.get("ts", utc_now_iso())),
        )

    def read_pressure(self) -> float:
        """用途：从 STATUS 帧读取当前压力（kPa）。"""
        return self.get_status().pressure_kpa


__all__ = ["SerialHardware"]
