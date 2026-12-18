# -*- coding: utf-8 -*-
"""模块职责：PC 仿真后端，模拟电机/阀门/泵/压力，并生成随填充度变化的确定性声波波形。

依赖：hal.base（接口与惰性数据工厂）、NumPy、标准库。
作者：寇豆码（Kou，工程师）。
关键约定：
    1. 固定随机种子（默认 42）保证 QA 端到端测试可复现；
    2. 泵开启后填充度 f 按 dt/fill_seconds 增长，波形按文档 7.4 公式合成：
       x(t) = (0.6+0.8f)·sin(2π·1000t)·exp(-(0.5-0.3f)·t) + N(0,noise)；
    3. 打开新段阀门时填充度归零，使每段都从"未达标"开始；
    4. 所有频率 Hz、压力 kPa、长度 mm、时间 s；波形为归一化无量纲值。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TYPE_CHECKING

import numpy as np

from .base import HardwareABC, HardwareError, new_acoustic_sample, new_hardware_status

if TYPE_CHECKING:  # 仅类型提示，避免模块级 import core
    from core.models import AcousticSample, HardwareStatus


class SimulatedHardware(HardwareABC):
    """仿真硬件：无需真实设备即可完整驱动闭环，并让声波判定自然收敛。"""

    def __init__(self, config: Dict[str, Any], seed: int = 42) -> None:
        """用途：按配置构造仿真后端；config 可为完整配置或 simulation 子字典。"""
        simulation_config: Dict[str, Any] = dict(config.get("simulation", config) or {})
        self._sample_rate_hz: int = int(simulation_config.get("sample_rate_hz", 10000))
        self._fill_seconds: float = max(0.1, float(simulation_config.get("fill_seconds", 6.0)))
        self._base_velocity_m_s: float = float(
            simulation_config.get("base_velocity_m_s", 1800.0)
        )
        self._noise_amplitude: float = max(0.0, float(simulation_config.get("noise_amplitude", 0.05)))
        self._seed: int = int(seed)
        self.rng: np.random.Generator = np.random.default_rng(self._seed)

        self.connected: bool = False
        self._position_mm: float = 0.0
        self._valves: Dict[int, bool] = {}
        self._pump_on: bool = False
        self._pressure_kpa: float = 0.0
        self._fill_ratio: float = 0.0
        self._segment_id: int = 0
        self._wave_duration_s: float = 0.1
        self._wave_rate_hz: int = self._sample_rate_hz

    def connect(self) -> bool:
        """用途：建立仿真连接，重置到安全初始状态并返回 True。"""
        self.connected = True
        self._pump_on = False
        self._pressure_kpa = 0.0
        self._fill_ratio = 0.0
        return True

    def disconnect(self) -> None:
        """用途：断开连接并关闭泵，保留位置与阀门状态便于观察。"""
        self.connected = False
        self._pump_on = False
        self._pressure_kpa = 0.0

    def get_status(self) -> "HardwareStatus":
        """用途：返回仿真硬件的当前状态快照。"""
        from core.models import utc_now_iso  # 局部导入：仅时间工具

        return new_hardware_status(
            connected=self.connected,
            motor_position_mm=self._position_mm,
            valves=dict(self._valves),
            pump_on=self._pump_on,
            pressure_kpa=self._pressure_kpa,
            timestamp=utc_now_iso(),
        )

    def move_motor_to(self, position_mm: float) -> bool:
        """用途：仿真电机立即移动到目标毫米位置。"""
        if not self.connected:
            raise HardwareError("仿真硬件未连接，无法移动电机")
        self._position_mm = float(position_mm)
        return True

    def set_valve(self, segment_id: int, open_flag: bool) -> bool:
        """用途：开闭指定段阀门；打开一个不同段时重置填充度，模拟新段开始注浆。"""
        if not self.connected:
            raise HardwareError("仿真硬件未连接，无法操作阀门")
        segment = int(segment_id)
        if open_flag and segment != self._segment_id:
            self._segment_id = segment
            self._fill_ratio = 0.0
        self._valves[segment] = bool(open_flag)
        return True

    def set_pump(self, on_flag: bool, pressure_kpa: float = 0.0) -> bool:
        """用途：启停泵并设置目标压力；停泵时压力归零。"""
        if not self.connected:
            raise HardwareError("仿真硬件未连接，无法操作注浆泵")
        self._pump_on = bool(on_flag)
        self._pressure_kpa = float(pressure_kpa) if self._pump_on else 0.0
        return True

    def sample_acoustic(self, duration_s: float, sample_rate_hz: float) -> "AcousticSample":
        """用途：先推进填充度，再按仿真公式合成一段声波波形并返回样本。"""
        if not self.connected:
            raise HardwareError("仿真硬件未连接，无法采集声波")
        duration = max(0.01, float(duration_s))
        rate = int(sample_rate_hz) if sample_rate_hz and sample_rate_hz > 0 else self._sample_rate_hz
        self._advance_fill(duration)
        waveform = self._synthesize_waveform(duration, rate)
        from core.models import utc_now_iso  # 局部导入：仅时间工具

        return new_acoustic_sample(
            segment_id=self._segment_id,
            sample_rate_hz=float(rate),
            samples=waveform,
            timestamp=utc_now_iso(),
        )

    def read_pressure(self) -> float:
        """用途：读取当前压力（kPa）；仿真后端直接返回设定值。"""
        return self._pressure_kpa

    def _advance_fill(self, dt_s: float) -> None:
        """用途：泵开启时按 dt/fill_seconds 增长填充度，上限 1.0。"""
        if self._pump_on:
            self._fill_ratio = min(1.0, self._fill_ratio + max(0.0, dt_s) / self._fill_seconds)

    def _synthesize_waveform(
        self,
        duration_s: Optional[float] = None,
        sample_rate_hz: Optional[int] = None,
    ) -> List[float]:
        """用途：按 x(t)=(0.6+0.8f)sin(2π·1000t)e^{-(0.5-0.3f)t}+N(0,noise) 生成波形。"""
        duration = float(duration_s) if duration_s is not None else self._wave_duration_s
        rate = int(sample_rate_hz) if sample_rate_hz is not None else self._wave_rate_hz
        self._wave_duration_s = duration
        self._wave_rate_hz = rate
        count = max(1, int(round(duration * rate)))
        time = np.arange(count, dtype=float) / float(rate)
        fill = self._fill_ratio
        amplitude = 0.6 + 0.8 * fill
        decay = 0.5 - 0.3 * fill
        carrier = np.sin(2.0 * np.pi * 1000.0 * time)
        envelope = np.exp(-decay * time)
        noise = self.rng.normal(0.0, self._noise_amplitude, count)
        return (amplitude * carrier * envelope + noise).tolist()

    @property
    def fill_ratio(self) -> float:
        """用途：只读属性，暴露当前填充度便于单测与界面显示。"""
        return self._fill_ratio

    @property
    def base_velocity_m_s(self) -> float:
        """用途：只读属性，暴露仿真基准声速（m/s）。"""
        return self._base_velocity_m_s


__all__ = ["SimulatedHardware"]
