# -*- coding: utf-8 -*-
"""模块职责：JSON + 换行分隔的通信帧编解码，含时间戳工具与静默容错解码器。

依赖：仅标准库（json / datetime / enum / typing）；core.models 只在函数内惰性导入。
作者：寇豆码（Kou，工程师）。
关键约定：
    1. 帧结构 {"type","seq","ts","payload"}，type 取自 FrameType，ts 为 ISO 8601 UTC；
    2. 一帧以 \\n（LF）结尾，单帧上限 8 KB；
    3. decode 对空行/坏 JSON/超长帧静默跳过并计数，绝不抛异常中断闭环；
    4. type/cmd 字符串与 firmware/*.ino 完全一致，无需翻译表。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:  # 仅类型提示，避免模块级 import core
    from core.models import Command

# 单帧最大字节数（8 KB）
MAX_FRAME_BYTES: int = 8192

# 波形帧最大字节数（64 KB）
# 波形帧的 samples 数组天然超出 8 KB 控制帧上限（1000 点 × 8 字符 ≈ 8.4 KB），
# 固件与串口后端均按整帧发送，因此 TCP 后端也必须放行 SCAN_DATA 波形帧，
# 否则默认采样参数下有线网络模式无法完成一次波形回传。
MAX_WAVEFORM_FRAME_BYTES: int = 65536


class FrameType(str, Enum):
    """帧类型枚举：心跳 / 状态 / 指令 / 波形 / 告警 / 应答 / 错误。"""

    HEARTBEAT = "HEARTBEAT"
    STATUS = "STATUS"
    COMMAND = "COMMAND"
    SCAN_DATA = "SCAN_DATA"
    ALERT = "ALERT"
    ACK = "ACK"
    ERROR = "ERROR"


def utc_timestamp() -> str:
    """用途：返回 ISO 8601 UTC 时间戳字符串，与数据库/日志时间格式一致。"""
    return datetime.now(timezone.utc).isoformat()


def _to_text(raw: Any) -> str:
    """用途：把 bytes/bytearray/str 统一转成字符串，无法转换时返回空串。"""
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw).decode("utf-8", errors="replace")
    return ""


class FrameCodec:
    """JSON 帧编解码器：换行分隔、静默容错、按原因计数跳过异常帧。"""

    def __init__(self, delimiter: str = "\n") -> None:
        """用途：构造编解码器；delimiter 默认 LF，四类计数器从零开始。"""
        self.delimiter: str = delimiter
        self.skipped_empty: int = 0
        self.skipped_bad_json: int = 0
        self.skipped_too_long: int = 0
        self.decoded_ok: int = 0

    def encode(
        self,
        frame_type: FrameType,
        payload: Optional[Dict[str, Any]],
        seq: int,
    ) -> bytes:
        """用途：把帧类型/序号/payload 编码为 JSON+换行分隔的 UTF-8 字节串。"""
        type_value = frame_type.value if isinstance(frame_type, FrameType) else str(frame_type)
        frame: Dict[str, Any] = {
            "type": type_value,
            "seq": int(seq),
            "ts": utc_timestamp(),
            "payload": dict(payload) if isinstance(payload, dict) else {},
        }
        text = json.dumps(frame, ensure_ascii=False, separators=(",", ":"), default=str)
        return (text + self.delimiter).encode("utf-8")

    def _parse_line(self, line: str) -> Optional[Dict[str, Any]]:
        """用途：解析单行文本；空行/超长/坏 JSON/字段缺失均静默计数并返回 None。"""
        stripped = line.strip()
        if not stripped:
            self.skipped_empty += 1
            return None
        size = len(stripped.encode("utf-8"))
        if size > MAX_FRAME_BYTES:
            # 仅放行 SCAN_DATA 波形帧，其余超长帧仍按坏帧丢弃
            if size > MAX_WAVEFORM_FRAME_BYTES or not self._is_waveform_frame(stripped):
                self.skipped_too_long += 1
                return None
        try:
            frame = json.loads(stripped)
        except (ValueError, TypeError):
            self.skipped_bad_json += 1
            return None
        if not isinstance(frame, dict):
            self.skipped_bad_json += 1
            return None
        if not all(key in frame for key in ("type", "seq", "ts", "payload")):
            self.skipped_bad_json += 1
            return None
        self.decoded_ok += 1
        return frame

    @staticmethod
    def _is_waveform_frame(text: str) -> bool:
        """用途：判断该行是否为波形帧（type=SCAN_DATA），用于放行超过控制帧上限的波形数据。"""
        try:
            frame = json.loads(text)
        except (ValueError, TypeError):
            return False
        if not isinstance(frame, dict):
            return False
        return str(frame.get("type", "")).upper() == FrameType.SCAN_DATA.value

    def decode(self, raw: bytes) -> Dict[str, Any]:
        """用途：解码输入中的第一帧有效对象；无任何有效帧时返回空字典，绝不抛异常。"""
        lines = _to_text(raw).split(self.delimiter)
        for line in lines:
            frame = self._parse_line(line)
            if frame is not None:
                return frame
        return {}

    def decode_many(self, raw: bytes) -> List[Dict[str, Any]]:
        """用途：一次解码多帧（串口缓冲区场景），坏帧静默跳过并返回全部有效帧。"""
        valid_frames: List[Dict[str, Any]] = []
        for line in _to_text(raw).split(self.delimiter):
            frame = self._parse_line(line)
            if frame is not None:
                valid_frames.append(frame)
        return valid_frames

    def frame_command(self, command: "Command", seq: int) -> bytes:
        """用途：把 core.models.Command 编码为下位机可识别的 COMMAND 帧。"""
        command_type = command.type.value if hasattr(command.type, "value") else str(command.type)
        payload: Dict[str, Any] = {"cmd": command_type}
        payload.update(dict(command.params or {}))
        return self.encode(FrameType.COMMAND, payload, seq)

    def parse_command(self, raw: bytes) -> "Command":
        """用途：解析 COMMAND 帧为 core.models.Command；帧无效时抛 ValueError。"""
        from core.models import Command, CommandType  # 局部导入：纯数据契约

        frame = self.decode(raw)
        payload = frame.get("payload")
        if not isinstance(payload, dict) or "cmd" not in payload:
            raise ValueError("帧中缺少有效 cmd 字段")
        params = {key: value for key, value in payload.items() if key != "cmd"}
        try:
            command_type = CommandType(str(payload["cmd"]))
        except ValueError as exc:
            raise ValueError(f"未知指令类型：{payload['cmd']}") from exc
        return Command(type=command_type, params=params)

    @property
    def skipped_total(self) -> int:
        """用途：返回累计跳过的异常帧总数，便于通信质量诊断。"""
        return self.skipped_empty + self.skipped_bad_json + self.skipped_too_long


__all__ = [
    "FrameCodec",
    "FrameType",
    "MAX_FRAME_BYTES",
    "MAX_WAVEFORM_FRAME_BYTES",
    "utc_timestamp",
]
