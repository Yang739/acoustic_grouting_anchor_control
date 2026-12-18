# -*- coding: utf-8 -*-
"""模块职责：声波信号小波去噪、多模态特征提取与"三选二 + 连续确认"达标判定。

依赖：core.models（数据契约）、NumPy（必需）、PyWavelets（可选，缺失时降级为滑动平均）。
作者：寇豆码（Kou，工程师）。
关键约定：
    1. 波形为归一化无量纲数组；长度 mm、声速 m/s、频率 Hz、衰减 dB；
    2. 基线由预扫描（泵关闭，填充度 f=0）设置，后续特征与基线相对比较；
    3. 判定规则：RMS 增益 ≥ 阈值 / 声速提升 ≥ 阈值 / 衰减下降 ≥ 阈值，至少满足 min_rules_passed 条；
    4. 连续确认次数由 ThresholdConfig.consecutive_pass_count 控制，由 FSM 计数，本类只给单次判定。
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional

import numpy as np

try:  # PyWavelets 可选：教学环境缺库时自动降级，闭环仍可运行
    import pywt

    _PYWT_AVAILABLE = True
except ImportError:  # pragma: no cover - 取决于安装环境
    pywt = None  # type: ignore[assignment]
    _PYWT_AVAILABLE = False

from .models import AcousticFeatures, Judgement, ThresholdConfig, utc_now_iso

logger = logging.getLogger(__name__)

# 由包络衰减系数估算等效声速时使用的参考衰减系数（对应仿真 f=0 的 0.5）
_REFERENCE_DECAY_ALPHA: float = 0.5
# 用于声速映射的参考采样时长（秒）；相对比较对时长不敏感
_REFERENCE_DURATION_S: float = 0.1
# 声速最大相对增益（衰减从参考值降到 0 时）
_MAX_VELOCITY_GAIN_RATIO: float = 0.6


class AcousticProcessor:
    """声波处理器：去噪 → 时/频域特征提取 → 与基线的达标判定。"""

    def __init__(
        self,
        wavelet: str = "db4",
        level: int = 3,
        base_velocity_m_s: float = 1800.0,
    ) -> None:
        """用途：构造处理器；wavelet/level 来自配置，base_velocity 为仿真基准声速（m/s）。"""
        self.wavelet: str = wavelet
        self.level: int = max(1, int(level))
        self.base_velocity_m_s: float = float(base_velocity_m_s)
        self.baseline: Optional[AcousticFeatures] = None
        # 参考衰减 dB：8.686 ≈ 20/ln(10)，由 alpha 与时长换算
        self._reference_attenuation_db: float = max(
            1e-6,
            (20.0 / np.log(10.0)) * _REFERENCE_DECAY_ALPHA * _REFERENCE_DURATION_S,
        )
        if not _PYWT_AVAILABLE:
            logger.warning("未安装 PyWavelets，去噪降级为三点滑动平均（闭环逻辑不受影响）")

    def set_baseline(self, features: AcousticFeatures) -> None:
        """用途：设置预扫描基线特征，作为所有后续达标判定的比较基准。"""
        self.baseline = features

    def denoise(self, samples: List[float]) -> List[float]:
        """用途：对波形去噪；优先使用小波软阈值，缺库时降级为三点滑动平均。"""
        array = np.asarray(samples, dtype=float)
        if array.size == 0:
            return []
        if array.size < 8:
            return array.tolist()
        if _PYWT_AVAILABLE and pywt is not None:
            try:
                coeffs = pywt.wavedec(
                    array,
                    self.wavelet,
                    level=self.level,
                    mode="periodization",
                )
                # 用最高层细节系数的中位绝对偏差估计噪声标准差
                sigma = float(np.median(np.abs(coeffs[-1]))) / 0.6745
                threshold = sigma * float(np.sqrt(2.0 * np.log(array.size)))
                if threshold > 1e-12:
                    # 只对最细一层细节系数做软阈值：声波主频（约 1 kHz）的能量集中在较粗层，
                    # 若对所有细节层统一阈值会把有效信号一并削掉，反而使波形失真。
                    denoised_coeffs = (
                        [coeffs[0]]
                        + list(coeffs[1:-1])
                        + [pywt.threshold(coeffs[-1], threshold * 0.5, mode="soft")]
                    )
                    result = pywt.waverec(denoised_coeffs, self.wavelet, mode="periodization")
                    return np.asarray(result[: array.size], dtype=float).tolist()
            except (ValueError, TypeError) as exc:  # 小波名称/长度不合法时安全降级
                logger.warning("小波去噪失败，改用滑动平均：%s", exc)
        # 降级方案：三点滑动平均，端点保持不变
        smoothed = np.copy(array)
        smoothed[1:-1] = (array[:-2] + 2.0 * array[1:-1] + array[2:]) / 4.0
        return smoothed.tolist()

    def _fit_decay(self, array: np.ndarray, sample_rate_hz: float) -> float:
        """用途：把波形分为若干窗口，用 log(RMS) 对时间的线性拟合估计包络衰减系数 alpha。"""
        size = int(array.size)
        if size < 4 or sample_rate_hz <= 0:
            return 0.0
        window_count = min(8, max(2, size // 10))
        window_size = max(1, size // window_count)
        rms_values: List[float] = []
        time_values: List[float] = []
        for index in range(window_count):
            start = index * window_size
            end = min(start + window_size, size)
            if start >= end:
                break
            window = array[start:end]
            rms = float(np.sqrt(np.mean(np.square(window))))
            rms_values.append(max(rms, 1e-9))
            time_values.append((start + end) / (2.0 * sample_rate_hz))
        if len(time_values) < 2:
            return 0.0
        slope, _ = np.polyfit(np.asarray(time_values), np.log(np.asarray(rms_values)), 1)
        # 包络为 exp(-alpha*t)，故斜率 = -alpha，取非负避免噪声导致负衰减
        return max(0.0, -float(slope))

    def _estimate_velocity(self, features: AcousticFeatures) -> float:
        """用途：由衰减下降比例估算等效声速（衰减越小、注浆越充分、声速越高）。"""
        attenuation_reduction = (self._reference_attenuation_db - features.attenuation_db) / self._reference_attenuation_db
        ratio = min(1.0, max(0.0, attenuation_reduction))
        return self.base_velocity_m_s * (1.0 + _MAX_VELOCITY_GAIN_RATIO * ratio)

    def extract_features(
        self,
        samples: List[float],
        sample_rate_hz: float,
        segment_id: int = 0,
    ) -> AcousticFeatures:
        """用途：对一段波形提取 RMS、峰值、主频、等效声速、衰减、反射系数与信噪比。"""
        sample_rate = float(sample_rate_hz) if sample_rate_hz > 0 else 10000.0
        array = np.asarray(samples, dtype=float)
        if array.size == 0:
            return AcousticFeatures(
                sample_rate_hz=sample_rate,
                timestamp=utc_now_iso(),
                segment_id=segment_id,
            )

        cleaned = np.asarray(self.denoise(array.tolist()), dtype=float)
        size = int(cleaned.size)
        rms = float(np.sqrt(np.mean(np.square(cleaned))))
        peak = float(np.max(np.abs(cleaned))) if size else 0.0

        # 频域：加 Hanning 窗抑制频谱泄漏，取正频率幅值最大处为主频
        windowed = cleaned * np.hanning(size) if size > 1 else cleaned
        spectrum = np.abs(np.fft.rfft(windowed))
        frequencies = np.fft.rfftfreq(size, 1.0 / sample_rate)
        if spectrum.size > 1:
            dominant_freq_hz = float(frequencies[int(np.argmax(spectrum[1:])) + 1])
            # 主频附近 ±5%（至少 50 Hz）视为信号带，带外视为噪声带
            bandwidth = max(50.0, dominant_freq_hz * 0.05)
            signal_mask = np.abs(frequencies - dominant_freq_hz) <= bandwidth
            signal_power = float(np.sum(np.square(spectrum[signal_mask])))
            noise_power = float(np.sum(np.square(spectrum[~signal_mask])))
            snr_db = float(
                10.0 * np.log10((signal_power + 1e-12) / (noise_power + 1e-12))
            )
        else:
            dominant_freq_hz = 0.0
            snr_db = 0.0

        # 时域/衰减域：包络衰减系数 → 衰减 dB → 等效声速
        decay_alpha = self._fit_decay(cleaned, sample_rate)
        duration_s = size / sample_rate
        attenuation_db = max(
            0.0,
            float((20.0 / np.log(10.0)) * decay_alpha * duration_s),
        )

        # 反射系数：前后半程去均值归一化互相关的绝对值，限制在 [0,1]
        half = size // 2
        reflection_coeff = 0.0
        if half >= 2 and size - half >= 2:
            first_half = cleaned[:half]
            second_half = cleaned[half : 2 * half]
            first_half = first_half - float(np.mean(first_half))
            second_half = second_half - float(np.mean(second_half))
            denominator = float(np.linalg.norm(first_half) * np.linalg.norm(second_half))
            if denominator > 1e-12:
                correlation = float(np.dot(first_half, second_half) / denominator)
                reflection_coeff = min(1.0, max(0.0, abs(correlation)))

        features = AcousticFeatures(
            rms=rms,
            peak=peak,
            dominant_freq_hz=dominant_freq_hz,
            velocity_m_s=0.0,  # 由 _estimate_velocity 基于 attenuation 填充
            attenuation_db=attenuation_db,
            reflection_coeff=reflection_coeff,
            snr_db=snr_db,
            sample_rate_hz=sample_rate,
            timestamp=utc_now_iso(),
            segment_id=segment_id,
            decay_alpha=decay_alpha,
        )
        features.velocity_m_s = self._estimate_velocity(features)
        return features

    def judge(
        self,
        features: AcousticFeatures,
        threshold: ThresholdConfig,
    ) -> Judgement:
        """用途：按三选二规则比较当前特征与基线，返回单次达标判定与中文理由。"""
        if self.baseline is None:
            return Judgement(
                passed=False,
                confidence=0.0,
                reasons=["尚未设置基线特征，无法判定"],
            )
        baseline: Any = self.baseline

        rms_gain_db = 20.0 * np.log10(
            max(features.rms, 1e-12) / max(baseline.rms, 1e-12)
        )
        velocity_gain_pct = (
            (features.velocity_m_s - baseline.velocity_m_s)
            / max(abs(baseline.velocity_m_s), 1e-12)
            * 100.0
        )
        attenuation_drop_pct = (
            (baseline.attenuation_db - features.attenuation_db)
            / max(abs(baseline.attenuation_db), 1e-12)
            * 100.0
        )

        checks = [
            (
                bool(rms_gain_db >= threshold.rms_gain_db_min),
                f"RMS 增益 {rms_gain_db:+.2f} dB（门限 {threshold.rms_gain_db_min:.2f} dB）",
            ),
            (
                bool(velocity_gain_pct >= threshold.velocity_gain_pct_min),
                f"声速提升 {velocity_gain_pct:+.2f}%（门限 {threshold.velocity_gain_pct_min:.2f}%）",
            ),
            (
                bool(attenuation_drop_pct >= threshold.attenuation_drop_pct_min),
                f"衰减下降 {attenuation_drop_pct:+.2f}%（门限 {threshold.attenuation_drop_pct_min:.2f}%）",
            ),
        ]
        passed_count = sum(1 for passed, _ in checks if passed)
        reasons = [
            f"{'满足' if passed else '未满足'}：{description}"
            for passed, description in checks
        ]
        reasons.append(
            f"共 {passed_count}/3 条规则满足，需至少 {threshold.min_rules_passed} 条"
        )
        return Judgement(
            passed=passed_count >= threshold.min_rules_passed,
            confidence=passed_count / 3.0,
            reasons=reasons,
        )


__all__ = ["AcousticProcessor"]
