# -*- coding: utf-8 -*-
"""模块职责：定义所有硬件访问的唯一抽象接口 HardwareABC、HardwareError 与后端工厂。

依赖：abc / typing；core.models 仅用 TYPE_CHECKING 做类型提示，运行时通过惰性工厂构造纯数据对象。
作者：寇豆码（Kou，工程师）。
关键约定：
    1. 上层只面向 HardwareABC 编程，仿真与串口后端语义完全一致；
    2. 硬件出错一律抛 HardwareError，由 GroutingController 捕获后转 FAULT；
    3. create_hardware 依据 config['hardware']['backend'] 在 simulated / serial / tcp 间切换，核心零改动；
    4. HAL 不 import core 的任何算法模块，只在构造数据对象时惰性导入 core.models（无循环依赖）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, TYPE_CHECKING

if TYPE_CHECKING:  # 仅类型提示，不在模块导入期依赖 core
    from core.models import AcousticSample, HardwareStatus


class HardwareError(Exception):
    """硬件访问异常：连接失败、读写失败、响应无效等统一抛出本异常。"""


def new_acoustic_sample(**kwargs: Any) -> "AcousticSample":
    """用途：惰性构造 core.models.AcousticSample，避免 HAL 模块级 import core。"""
    from core.models import AcousticSample  # 局部导入：纯数据类，无算法依赖

    return AcousticSample(**kwargs)


def new_hardware_status(**kwargs: Any) -> "HardwareStatus":
    """用途：惰性构造 core.models.HardwareStatus，保证跨层数据契约唯一。"""
    from core.models import HardwareStatus  # 局部导入：纯数据类，无算法依赖

    return HardwareStatus(**kwargs)


class HardwareABC(ABC):
    """硬件抽象基类：电机、阀门、泵、声波采样与压力读取的统一接口。"""

    connected: bool = False

    @abstractmethod
    def connect(self) -> bool:
        """用途：建立与后端（仿真或真机）的连接，成功返回 True。"""

    @abstractmethod
    def disconnect(self) -> None:
        """用途：安全断开连接并关闭泵，供停止/退出时调用。"""

    @abstractmethod
    def get_status(self) -> "HardwareStatus":
        """用途：返回当前硬件状态快照（位置/阀门/泵/压力/时间戳）。"""

    @abstractmethod
    def move_motor_to(self, position_mm: float) -> bool:
        """用途：把电机移动到指定毫米位置，成功返回 True。"""

    @abstractmethod
    def set_valve(self, segment_id: int, open_flag: bool) -> bool:
        """用途：打开或关闭指定段的阀门，成功返回 True。"""

    @abstractmethod
    def set_pump(self, on_flag: bool, pressure_kpa: float = 0.0) -> bool:
        """用途：启停注浆泵并设置目标压力（kPa），成功返回 True。"""

    @abstractmethod
    def sample_acoustic(self, duration_s: float, sample_rate_hz: float) -> "AcousticSample":
        """用途：采集一段声波波形，返回带段号/采样率/时间戳的样本。"""

    @abstractmethod
    def read_pressure(self) -> float:
        """用途：读取当前管路压力（kPa）。"""


def create_hardware(config: Dict[str, Any]) -> HardwareABC:
    """用途：工厂函数，按配置创建仿真/串口/TCP 后端；未知后端抛 HardwareError。"""
    hardware_config: Dict[str, Any] = dict(config.get("hardware", {}) or {})
    backend = str(hardware_config.get("backend", "simulated")).strip().lower()
    simulation_config: Dict[str, Any] = dict(config.get("simulation", {}) or {})

    if backend in ("simulated", "simulation", "sim"):
        from .simulated import SimulatedHardware

        return SimulatedHardware(
            config=config,
            seed=int(simulation_config.get("seed", 42)),
        )

    if backend in ("serial", "uart"):
        from .serial_hw import SerialHardware

        serial_config: Dict[str, Any] = dict(hardware_config.get("serial", {}) or {})
        return SerialHardware(
            port=str(serial_config.get("port", "COM3")),
            baudrate=int(serial_config.get("baudrate", 115200)),
            timeout=float(serial_config.get("timeout_s", 1.0)),
        )

    if backend in ("tcp", "ethernet", "net"):
        from .tcp_hw import TcpHardware

        tcp_config: Dict[str, Any] = dict(hardware_config.get("tcp", {}) or {})
        return TcpHardware(
            host=str(tcp_config.get("host", "127.0.0.1")),
            port=int(tcp_config.get("port", 5000)),
            timeout_s=float(tcp_config.get("timeout_s", 2.0)),
            heartbeat_s=float(tcp_config.get("heartbeat_s", 5.0)),
        )

    raise HardwareError(f"未知的硬件后端：{backend}（可选 simulated / serial / tcp）")


__all__ = ["HardwareABC", "HardwareError", "create_hardware", "new_acoustic_sample", "new_hardware_status"]
