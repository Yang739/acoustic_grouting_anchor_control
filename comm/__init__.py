# -*- coding: utf-8 -*-
"""通信包标记：对外导出 JSON 帧编解码器与帧类型。

依赖：仅 frame.py（标准库 json / datetime）。
作者：寇豆码（Kou，工程师）。
"""

from .frame import FrameCodec, FrameType, utc_timestamp

__all__ = ["FrameCodec", "FrameType", "utc_timestamp"]
