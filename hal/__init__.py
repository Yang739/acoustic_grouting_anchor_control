# -*- coding: utf-8 -*-
"""硬件适配包标记：对外导出抽象基类、工厂与三种后端实现。

依赖：base / simulated / serial_hw / tcp_hw；串口库在函数内部延迟导入，
socket 为标准库且仅在 connect() 时建立连接，无硬件/无网络环境可安全 import。
作者：寇豆码（Kou，工程师）。
"""

from .base import HardwareABC, HardwareError, create_hardware
from .serial_hw import SerialHardware
from .simulated import SimulatedHardware
from .tcp_hw import TcpHardware

__all__ = [
    "HardwareABC",
    "HardwareError",
    "SerialHardware",
    "SimulatedHardware",
    "TcpHardware",
    "create_hardware",
]
