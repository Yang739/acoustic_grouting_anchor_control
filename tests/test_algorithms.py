# -*- coding: utf-8 -*-
"""模块职责：声波特征提取/达标判定与围岩分级决策的单元测试。

依赖：pytest、NumPy、core.acoustic、core.decision、core.models。
作者：寇豆码（Kou，工程师）。
"""

from __future__ import annotations

import numpy as np
import pytest

from core.acoustic import AcousticProcessor
from core.decision import DecisionEngine
from core.models import (
    AcousticFeatures,
    RockGrade,
    SegmentConfig,
    ThresholdConfig,
)

SAMPLE_RATE_HZ = 10000
SAMPLE_COUNT = 1000


def synthetic_wave(fill: float, noise: float = 0.0) -> list[float]:
    """用途：按架构文档 7.4 公式生成仿真波形 x(t)=(0.6+0.8f)sin(2π·1000t)e^{-(0.5-0.3f)t}+N(0,noise)。"""
    time = np.arange(SAMPLE_COUNT, dtype=float) / SAMPLE_RATE_HZ
    signal = (
        (0.6 + 0.8 * fill)
        * np.sin(2.0 * np.pi * 1000.0 * time)
        * np.exp(-(0.5 - 0.3 * fill) * time)
    )
    if noise > 0.0:
        signal = signal + np.random.default_rng(7).normal(0.0, noise, SAMPLE_COUNT)
    return signal.tolist()


def test_denoise_reduces_noise() -> None:
    """去噪：含噪波形去噪后应更接近干净波形。"""
    clean = np.asarray(synthetic_wave(0.5), dtype=float)
    noisy = clean + np.random.default_rng(7).normal(0.0, 0.12, SAMPLE_COUNT)
    processor = AcousticProcessor(wavelet="db4", level=3)
    denoised = np.asarray(processor.denoise(noisy.tolist()), dtype=float)

    assert denoised.shape == noisy.shape
    mse_before = float(np.mean(np.square(noisy - clean)))
    mse_after = float(np.mean(np.square(denoised - clean)))
    assert mse_after < mse_before


def test_extract_features_of_1000hz_wave() -> None:
    """特征提取：主频约 1000 Hz，RMS/峰值/声速为正，反射系数在 [0,1]。"""
    processor = AcousticProcessor()
    features = processor.extract_features(
        synthetic_wave(0.5), SAMPLE_RATE_HZ, segment_id=2
    )
    assert features.rms > 0.0
    assert features.peak >= features.rms
    assert abs(features.dominant_freq_hz - 1000.0) < 200.0
    assert features.velocity_m_s > 0.0
    assert features.attenuation_db >= 0.0
    assert 0.0 <= features.reflection_coeff <= 1.0
    assert features.sample_rate_hz == pytest.approx(SAMPLE_RATE_HZ)
    assert features.segment_id == 2


def test_empty_samples_returns_zero_features() -> None:
    """空波形：返回全零特征而不抛异常。"""
    features = AcousticProcessor().extract_features([], SAMPLE_RATE_HZ)
    assert features.rms == 0.0
    assert features.timestamp != ""


def test_judge_three_of_two_rule() -> None:
    """达标判定：三选二通过；仅一条满足时不通过；无基线不通过。"""
    processor = AcousticProcessor()
    processor.set_baseline(
        AcousticFeatures(rms=1.0, velocity_m_s=1800.0, attenuation_db=0.4)
    )
    threshold = ThresholdConfig(min_rules_passed=2)

    # RMS +5.4dB、声速 +5.6%、衰减未下降 → 两条满足
    judgement = processor.judge(
        AcousticFeatures(rms=1.3, velocity_m_s=1900.0, attenuation_db=0.4),
        threshold,
    )
    assert judgement.passed is True
    assert judgement.confidence == pytest.approx(2.0 / 3.0)
    assert len(judgement.reasons) == 4

    # 仅 RMS 一条满足
    assert (
        processor.judge(
            AcousticFeatures(rms=1.3, velocity_m_s=1800.0, attenuation_db=0.4),
            threshold,
        ).passed
        is False
    )

    # 未设置基线时一律不通过
    assert (
        AcousticProcessor()
        .judge(AcousticFeatures(rms=2.0, velocity_m_s=3000.0), threshold)
        .passed
        is False
    )


def test_features_converge_as_fill_grows() -> None:
    """闭环语义：填充度低时未达标，填充度高时自然达标。"""
    processor = AcousticProcessor(base_velocity_m_s=1800.0)
    baseline = processor.extract_features(synthetic_wave(0.0), SAMPLE_RATE_HZ)
    processor.set_baseline(baseline)
    threshold = ThresholdConfig()

    early = processor.extract_features(synthetic_wave(0.05), SAMPLE_RATE_HZ)
    late = processor.extract_features(synthetic_wave(0.6), SAMPLE_RATE_HZ)
    assert processor.judge(early, threshold).passed is False
    assert processor.judge(late, threshold).passed is True
    assert late.velocity_m_s > early.velocity_m_s
    assert late.attenuation_db < early.attenuation_db


def test_decision_rule_classification() -> None:
    """决策分级：低声速高衰减→松动圈；高声速低衰减→稳定区。"""
    engine = DecisionEngine()
    loose = engine.classify(
        AcousticFeatures(rms=0.3, velocity_m_s=1600.0, attenuation_db=0.9)
    )
    stable = engine.classify(
        AcousticFeatures(rms=1.0, velocity_m_s=2200.0, attenuation_db=0.2)
    )
    fracture = engine.classify(
        AcousticFeatures(rms=0.7, velocity_m_s=1850.0, attenuation_db=0.35)
    )
    assert loose == RockGrade.LOOSE
    assert stable == RockGrade.STABLE
    assert fracture == RockGrade.FRACTURE


def test_decision_advice_and_model_fallback() -> None:
    """建议：压力受段配置与分级系数影响且不超上限；无模型时 predict 返回空列表。"""
    engine = DecisionEngine()
    segment = SegmentConfig(segment_id=1, depth_mm=300, target_pressure_kpa=380)
    result = engine.advise(
        AcousticFeatures(rms=0.3, velocity_m_s=1600.0, attenuation_db=0.9),
        RockGrade.LOOSE,
        segment,
    )
    assert result.grade == RockGrade.LOOSE
    assert result.pressure_kpa <= 400.0
    assert result.need_more is True
    assert "松动圈" in result.advice
    assert result.warning != ""

    assert engine.predict([[1600.0, 0.9, 0.3, 1000.0, 10.0]]) == []


def test_fit_and_predict_when_sklearn_available() -> None:
    """模型接口：有 scikit-learn 时可训练并推理；无库时静默降级不报错。"""
    engine = DecisionEngine()
    engine.fit(
        [
            [1600.0, 0.9, 0.3, 1000.0, 10.0],
            [2200.0, 0.2, 1.0, 1000.0, 20.0],
        ],
        ["LOOSE", "STABLE"],
    )
    if engine.model is None:
        assert engine.predict([[1600.0, 0.9, 0.3, 1000.0, 10.0]]) == []
    else:
        prediction = engine.predict([[1600.0, 0.9, 0.3, 1000.0, 10.0]])
        assert len(prediction) == 1
        assert isinstance(prediction[0], RockGrade)


if __name__ == "__main__":  # 便于学生直接 python tests/test_algorithms.py
    raise SystemExit(pytest.main([__file__]))
