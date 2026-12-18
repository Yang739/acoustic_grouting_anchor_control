# -*- coding: utf-8 -*-
"""模块职责：井下有线 TCP 后端，用 socket + FrameCodec 与下位机/串口服务器通信。

依赖：hal.base、comm.frame、标准库 socket；core.models 仅惰性导入纯数据类。
作者：寇豆码（Kou，工程师）。
关键约定：
    1. 对外语义与 SerialHardware / SimulatedHardware 完全一致，GroutingController 零改动；
    2. 帧结构、cmd 字符串与串口/firmware 完全相同，按 seq 配对，错序抛 HardwareError；
    3. 上位机作 client，connect() 才真正建立连接；import 本模块无网络副作用；
    4. MVP 提供"断线/超时 → HardwareError"安全路径，自动重连与 HEARTBEAT 帧留 P1。
"""

from __future__ import annotations

import json
import socket
from typing import Any, Dict, TYPE_CHECKING

from comm.frame import MAX_FRAME_BYTES, MAX_WAVEFORM_FRAME_BYTES, FrameCodec, FrameType
from .base import HardwareABC, HardwareError, new_acoustic_sample, new_hardware_status

if TYPE_CHECKING:  # 仅类型提示，避免模块级 import core
    from core.models import AcousticSample, HardwareStatus


class TcpHardware(HardwareABC):
    """TCP 硬件：通过换行分隔的 JSON 帧请求-响应驱动有线真机（需下位机配合）。"""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5000,
        timeout_s: float = 2.0,
        heartbeat_s: float = 5.0,
    ) -> None:
        """用途：构造 TCP 后端；此时不建立连接，connect() 才真正握手。"""
        self.host: str = str(host)
        self.port: int = int(port)
        self.timeout_s: float = float(timeout_s)
        self.heartbeat_s: float = float(heartbeat_s)  # P1 心跳/重连间隔的配置占位
        self.sock: Any = None
        self.codec: FrameCodec = FrameCodec()
        self.seq: int = 0
        self.connected: bool = False
        self._rx_buffer: bytes = b""

    def connect(self) -> bool:
        """用途：建立 TCP 连接；失败时抛 HardwareError 交由控制器转 FAULT。"""
        try:
            self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
            self.sock.settimeout(self.timeout_s)
            self.connected = True
            self._rx_buffer = b""
        except OSError as exc:
            self.sock = None
            self.connected = False
            raise HardwareError(f"连接 TCP {self.host}:{self.port} 失败：{exc}") from exc
        return self.connected

    def disconnect(self) -> None:
        """用途：关闭 socket 并清空接收缓冲，标记断线。"""
        self.connected = False
        if self.sock is None:
            return
        old_socket = self.sock
        self.sock = None
        self._rx_buffer = b""
        try:
            old_socket.close()
        except OSError as exc:
            raise HardwareError(f"关闭 TCP 连接失败：{exc}") from exc

    def _recv_frame(self) -> bytes:
        """用途：循环 recv 直到凑齐一个换行分隔帧；控制帧上限 8 KB，波形帧上限 64 KB。"""
        if self.sock is None:
            raise HardwareError("TCP 未连接，无法接收帧")
        while True:
            if b"\n" in self._rx_buffer:
                raw, _, rest = self._rx_buffer.partition(b"\n")
                self._rx_buffer = rest
                if not raw.strip():
                    continue  # 空行静默跳过，与 FrameCodec 的容错约定一致
                if len(raw) > MAX_FRAME_BYTES and not self._is_waveform_frame(raw):
                    raise HardwareError(f"响应帧超过 {MAX_FRAME_BYTES} 字节上限")
                return raw + b"\n"
            try:
                chunk = self.sock.recv(4096)
            except OSError as exc:
                self.connected = False
                raise HardwareError(f"TCP 接收失败：{exc}") from exc
            if not chunk:
                self.connected = False
                raise HardwareError("TCP 连接已断开")
            self._rx_buffer += chunk
            if len(self._rx_buffer) > MAX_WAVEFORM_FRAME_BYTES:
                raise HardwareError(f"响应帧超过 {MAX_WAVEFORM_FRAME_BYTES} 字节上限且未见换行符")

    @staticmethod
    def _is_waveform_frame(raw: bytes) -> bool:
        """用途：判断整帧是否为波形帧（type=SCAN_DATA），波形帧允许超过 8 KB 控制帧上限。"""
        try:
            frame = json.loads(raw.decode("utf-8"))
        except (ValueError, TypeError, UnicodeDecodeError):
            return False
        if not isinstance(frame, dict):
            return False
        return str(frame.get("type", "")).upper() == FrameType.SCAN_DATA.value

    def _request(self, frame_type: FrameType, payload: Dict[str, Any]) -> Dict[str, Any]:
        """用途：发送一帧请求并校验同序号响应，返回 payload；异常统一抛 HardwareError。"""
        if not self.connected or self.sock is None:
            raise HardwareError("TCP 未连接，无法收发帧")
        self.seq += 1
        sequence = self.seq
        raw = self.codec.encode(frame_type, payload, sequence)
        try:
            self.sock.sendall(raw)
            response = self._recv_frame()
        except HardwareError:
            self.connected = False
            raise
        except OSError as exc:
            self.connected = False
            raise HardwareError(f"TCP 读写失败：{exc}") from exc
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
        if str(frame.get("type", "")).upper() == FrameType.ERROR.value:
            reason = frame_payload.get("reason") or frame_payload.get("error") or "下位机返回错误帧"
            raise HardwareError(f"下位机错误：{reason}")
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
        """用途：下发 SET_PUMP 指令，返回下位机确认结果（参数名仍为 pressure_kpa）。"""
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


__all__ = ["TcpHardware"]
