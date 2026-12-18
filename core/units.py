# -*- coding: utf-8 -*-
"""模块职责：MPa 与 kPa 的单点纯换算（1 MPa = 1000 kPa），供配置边界与日志展示使用。

依赖：仅标准库 typing；本模块零外部依赖、零副作用，core 层可安全 import。
作者：寇豆码（Kou，工程师）。
关键约定：
    1. 换算只发生在边界；内部字段（pressure_kpa / SET_PUMP.pressure_kpa / DB 列）恒为 kPa；
    2. 本模块只做换算，不做 clamp；负值与上限裁剪仍由 DecisionEngine.advise() 负责；
    3. 浮点结果统一 round 到 6 位，比较时用容差，禁止散落硬编码 *1000 / /1000。
"""

from __future__ import annotations

KPA_PER_MPA: float = 1000.0


def mpa_to_kpa(mpa: float) -> float:
    """用途：把配置/标准表中的 MPa 数值换算为内部 kPa，保留 6 位小数。"""
    return round(float(mpa) * KPA_PER_MPA, 6)


def kpa_to_mpa(kpa: float) -> float:
    """用途：把内部 kPa 换算为对外展示的 MPa 数值，保留 6 位小数。"""
    return round(float(kpa) / KPA_PER_MPA, 6)


def format_pressure_mpa(kpa: float) -> str:
    """用途：把内部 kPa 压力格式化为两位小数的 MPa 文案，如 "0.40 MPa"。"""
    return f"{kpa_to_mpa(kpa):.2f} MPa"


__all__ = ["KPA_PER_MPA", "format_pressure_mpa", "kpa_to_mpa", "mpa_to_kpa"]
