# -*- coding: utf-8 -*-
"""模块职责：围岩分级、按需定注建议与 scikit-learn 随机森林热插拔接口。

依赖：core.models（数据契约）、标准库 logging/pickle；scikit-learn 为可选（缺失时规则兜底）。
作者：寇豆码（Kou，工程师）。
关键约定：
    1. 未加载模型时自动降级为阈值规则，保证任何环境都能跑通闭环；
    2. 分级结果只作为建议字段下发，FSM 的达标切换仍以声波判定为准；
    3. 模型文件路径可配置；本期不训练模型，仅预留 fit/predict/load_model 供后续使用；
    4. 增量四等级与标准表均以普通 dict 经 rules 注入，本模块不读配置文件、不依赖 HAL/comm/data/host。
"""

from __future__ import annotations

import copy
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .models import (
    AcousticFeatures,
    DecisionResult,
    RockGrade,
    SegmentConfig,
)

logger = logging.getLogger(__name__)

# 默认规则阈值（学生可按试验台数据修改）
DEFAULT_RULES: Dict[str, Any] = {
    "velocity_loose_max": 1700.0,   # 声速低于此值判为松动圈（m/s）
    "velocity_fracture_max": 2000.0,  # 声速低于此值判为裂隙带（m/s）
    "attenuation_loose_min": 0.8,   # 衰减高于此值判为松动圈（dB）
    "attenuation_stable_max": 0.4,  # 衰减低于此值才可能判为稳定区（dB）
    "pressure_factor": {
        "UNKNOWN": 1.0,
        "STABLE": 0.8,   # 稳定区低压渗透
        "FRACTURE": 1.0,  # 裂隙带常压充填
        "LOOSE": 1.2,    # 松动圈高压劈裂
        "SLIGHT": 0.6,   # 新增：轻微损伤稀浆低压渗透
    },
    "max_pressure_kpa": 400.0,   # R1：绝不改，无参引擎上限恒为 400
    "grade_scheme": "legacy",    # 新增：legacy（默认三分类）| standard（四级）
    "criteria": {},              # 新增：standard 四级判据阈值，缺失时用内置默认值
    "standard_table": {},        # 新增：grade_table 原样 dict，由配置层注入
}

# 分级对应的中文注浆建议
_ADVICE_TEXT: Dict[RockGrade, str] = {
    RockGrade.UNKNOWN: "特征不足，建议先补做预扫描再决定注浆策略。",
    RockGrade.STABLE: "稳定区：岩体完整性较好，建议低压渗透注浆或不注，重在封填微裂隙。",
    RockGrade.FRACTURE: "裂隙带：存在明显裂隙，建议常压细水泥充填，注浆后复核声波衰减。",
    RockGrade.LOOSE: "松动圈：岩体破碎、波速低衰减大，建议提高压力并采用先微后宏的分段注浆。",
}

# standard 模式四级判据的内置占位阈值（与 config/standard_table.json 一致，可被 rules["criteria"] 覆盖）
_DEFAULT_STANDARD_CRITERIA: Dict[str, float] = {
    "velocity_intact_min": 2000.0,
    "attenuation_intact_max": 0.4,
    "velocity_slight_min": 1900.0,
    "attenuation_slight_max": 0.6,
    "velocity_fracture_max": 1700.0,
    "attenuation_severe_min": 1.2,
}

# 未注入标准表或未知等级时的兜底空条目；字段与 standard_table.json 逐项对齐
_EMPTY_STANDARD_ENTRY: Dict[str, Any] = {
    "business_grade": "",
    "acoustic_signature": "",
    "judgement": "",
    "grouting_position": "",
    "pressure_range_mpa": {"min": 0.0, "max": 0.0, "label": ""},
    "grout": "",
    "control_note": "",
    "need_more": False,
}


class DecisionEngine:
    """决策引擎：规则分级 + 注浆建议 + 可选随机森林推理。"""

    def __init__(self, rules: Optional[Dict[str, Any]] = None) -> None:
        """用途：构造引擎；rules 为覆盖 DEFAULT_RULES 的规则字典，模型默认为未加载。"""
        self.rules: Dict[str, Any] = dict(DEFAULT_RULES)
        if rules:
            for key, value in rules.items():
                if key == "pressure_factor" and isinstance(value, dict):
                    factor = dict(self.rules["pressure_factor"])
                    factor.update(value)
                    self.rules["pressure_factor"] = factor
                else:
                    self.rules[key] = value
        self.model: Optional[Any] = None
        self._training_data: Optional[tuple] = None

    def _rule_classify(self, features: AcousticFeatures) -> RockGrade:
        """用途：无模型时使用阈值规则把声波特征映射为围岩分级。"""
        velocity = float(features.velocity_m_s)
        attenuation = float(features.attenuation_db)
        if velocity <= 0.0 and features.rms <= 0.0:
            return RockGrade.UNKNOWN
        if (
            velocity < float(self.rules["velocity_loose_max"])
            or attenuation > float(self.rules["attenuation_loose_min"])
        ):
            return RockGrade.LOOSE
        if (
            velocity < float(self.rules["velocity_fracture_max"])
            or attenuation > float(self.rules["attenuation_stable_max"])
        ):
            return RockGrade.FRACTURE
        return RockGrade.STABLE

    def classify_standard(self, features: AcousticFeatures) -> RockGrade:
        """用途：standard 模式四级判据，按"高声速低衰减 → 低声速高衰减"顺序匹配。

        阈值取 rules["criteria"]，缺键或非法值回退 _DEFAULT_STANDARD_CRITERIA。
        判据顺序：UNKNOWN → STABLE → SLIGHT → LOOSE → FRACTURE（回退）。
        """
        injected = self.rules.get("criteria")
        criteria: Dict[str, float] = dict(_DEFAULT_STANDARD_CRITERIA)
        if isinstance(injected, dict):
            criteria.update(injected)

        def criterion(name: str) -> float:
            """用途：读取单个阈值，非法值回退内置占位值，避免脏配置中断闭环。"""
            try:
                return float(criteria.get(name, _DEFAULT_STANDARD_CRITERIA[name]))
            except (TypeError, ValueError):
                return _DEFAULT_STANDARD_CRITERIA[name]

        velocity = float(features.velocity_m_s)
        attenuation = float(features.attenuation_db)
        if velocity <= 0.0 and float(features.rms) <= 0.0:
            return RockGrade.UNKNOWN
        if (
            velocity >= criterion("velocity_intact_min")
            and attenuation <= criterion("attenuation_intact_max")
        ):
            return RockGrade.STABLE
        if (
            velocity >= criterion("velocity_slight_min")
            and attenuation <= criterion("attenuation_slight_max")
        ):
            return RockGrade.SLIGHT
        if (
            velocity < criterion("velocity_fracture_max")
            or attenuation > criterion("attenuation_severe_min")
        ):
            return RockGrade.LOOSE
        return RockGrade.FRACTURE

    def standard_of(self, grade: RockGrade) -> Dict[str, Any]:
        """用途：按等级查询注入的标准表条目；未注入表或未知等级返回空条目，绝不抛异常。"""
        table = self.rules.get("standard_table")
        if not isinstance(table, dict):
            return copy.deepcopy(_EMPTY_STANDARD_ENTRY)
        key = grade.value if isinstance(grade, RockGrade) else str(grade)
        entry = table.get(key)
        if isinstance(entry, dict):
            return entry
        return copy.deepcopy(_EMPTY_STANDARD_ENTRY)

    def format_standard_table(self) -> str:
        """用途：把注入的标准表格式化为可读文本，供 CLI 与调试使用。"""
        table = self.rules.get("standard_table")
        if not isinstance(table, dict):
            table = {}
        lines: list[str] = ["四级注浆标准表：", "=" * 72]
        printed = 0
        for key in ("STABLE", "SLIGHT", "FRACTURE", "LOOSE", "UNKNOWN"):
            entry = table.get(key)
            if not isinstance(entry, dict):
                continue
            printed += 1
            raw_pressure = entry.get("pressure_range_mpa")
            if isinstance(raw_pressure, dict):
                pressure_label = str(raw_pressure.get("label", ""))
            else:
                pressure_label = str(raw_pressure or "")
            lines.append(
                f"[{key}] {entry.get('business_grade', '')}｜声波：{entry.get('acoustic_signature', '')}"
            )
            lines.append(
                f"    判识：{entry.get('judgement', '')}；注浆位置：{entry.get('grouting_position', '')}"
            )
            lines.append(f"    压力：{pressure_label}；浆液：{entry.get('grout', '')}")
            lines.append(f"    控制：{entry.get('control_note', '')}")
        if printed == 0:
            lines.append("（尚未注入标准表，可通过 config/standard_table.json 配置）")
        lines.append("-" * 72)
        criteria_text = "，".join(
            f"{key}={value}" for key, value in self.rules.get("criteria", {}).items()
        )
        if criteria_text:
            lines.append(f"判据阈值（可被 grading.criteria 覆盖）：{criteria_text}")
        lines.append("=" * 72)
        return "\n".join(lines)

    def _standard_advice(self, grade: RockGrade, base: str) -> str:
        """用途：standard 模式把标准表的等级/控制说明/浆液/压力区间拼进 advice。

        LOOSE 的 control_note 以"松动圈："开头，故增强后仍含"松动圈"三字（红线 R3）。
        """
        entry = self.standard_of(grade)
        business = str(entry.get("business_grade", "")) or grade.value
        note = str(entry.get("control_note", "")) or base
        advice = f"{business}：{note}"
        position = str(entry.get("grouting_position", ""))
        if position and position != "——":
            advice += f" 注浆位置：{position}。"
        grout = str(entry.get("grout", ""))
        if grout and grout != "——":
            advice += f" 当前浆液：{grout}。"
        raw_pressure = entry.get("pressure_range_mpa")
        if isinstance(raw_pressure, dict):
            pressure_label = str(raw_pressure.get("label", ""))
        else:
            pressure_label = str(raw_pressure or "")
        if pressure_label:
            advice += f" 标准压力区间：{pressure_label}。"
        return advice

    def classify(self, features: AcousticFeatures) -> RockGrade:
        """用途：优先用已加载模型分级，失败或未加载时按 grade_scheme 分派规则分级。"""
        if self.model is not None:
            try:
                sample = [
                    float(features.velocity_m_s),
                    float(features.attenuation_db),
                    float(features.rms),
                    float(features.dominant_freq_hz),
                    float(features.snr_db),
                ]
                predicted = self.model.predict([sample])
                grade = RockGrade(str(predicted[0]))
                return grade
            except Exception as exc:  # 模型异常不应中断闭环
                logger.warning("模型推理失败，降级为规则分级：%s", exc)
        scheme = str(self.rules.get("grade_scheme", "legacy")).strip().lower()
        if scheme == "standard":
            return self.classify_standard(features)
        # 默认 legacy：原三分类判据一行不改，保护 65 测试（红线 R2）
        return self._rule_classify(features)

    def advise(
        self,
        features: AcousticFeatures,
        grade: RockGrade,
        segment: SegmentConfig,
    ) -> DecisionResult:
        """用途：依据分级给出建议压力、浆液策略、是否需补注与告警信息。

        原压力计算/clamp/warning 逻辑一行不改；standard 模式额外用标准表填充 4 个新字段，
        legacy 模式（含无参引擎）的 advice 与 need_more 与原有行为逐字一致。
        """
        factors: Dict[str, float] = dict(self.rules["pressure_factor"])
        factor = float(factors.get(grade.value, 1.0))
        max_pressure = float(self.rules["max_pressure_kpa"])
        pressure = min(max(0.0, segment.target_pressure_kpa * factor), max_pressure)
        warning = ""
        if pressure >= max_pressure * 0.9:
            warning = "建议压力接近硬上限，请人工复核泵与管路承压。"
        elif grade == RockGrade.LOOSE:
            warning = "松动圈可能需要二次注浆，请保留样本用于预警模型训练。"
        advice = _ADVICE_TEXT.get(grade, _ADVICE_TEXT[RockGrade.UNKNOWN])
        if segment.grout_type:
            advice += f" 当前浆液类型：{segment.grout_type}。"

        scheme = str(self.rules.get("grade_scheme", "legacy")).strip().lower()
        table = self.rules.get("standard_table")
        has_table = isinstance(table, dict) and bool(table)
        entry = self.standard_of(grade)
        pressure_range_mpa = ""
        grout = ""
        control_note = ""
        standard_grade = ""
        if has_table:
            raw_pressure = entry.get("pressure_range_mpa")
            if isinstance(raw_pressure, dict):
                pressure_range_mpa = str(raw_pressure.get("label", ""))
            else:
                pressure_range_mpa = str(raw_pressure or "")
            grout = str(entry.get("grout", ""))
            control_note = str(entry.get("control_note", ""))
            standard_grade = str(entry.get("business_grade", ""))
        need_more = grade in (RockGrade.LOOSE, RockGrade.FRACTURE)
        if scheme == "standard" and has_table and "need_more" in entry:
            need_more = bool(entry["need_more"])
        if scheme == "standard" and has_table:
            advice = self._standard_advice(grade, advice)

        return DecisionResult(
            grade=grade,
            advice=advice,
            pressure_kpa=pressure,
            need_more=need_more,
            warning=warning,
            pressure_range_mpa=pressure_range_mpa,
            grout=grout,
            control_note=control_note,
            standard_grade=standard_grade,
        )

    def load_model(self, path: str) -> None:
        """用途：从 pickle/joblib 文件加载训练好的模型；失败时保持规则兜底。"""
        model_path = Path(path)
        try:
            try:
                import joblib  # type: ignore[import-not-found]

                self.model = joblib.load(str(model_path))
            except ImportError:
                with model_path.open("rb") as handle:
                    self.model = pickle.load(handle)
            logger.info("决策模型已加载：%s", model_path)
        except Exception as exc:
            self.model = None
            logger.warning("加载模型失败，继续使用规则兜底：%s -> %s", model_path, exc)

    def fit(self, X: List[Sequence[float]], y: List[str]) -> None:
        """用途：用样本训练随机森林；缺 scikit-learn 时仅缓存数据并给出提示。"""
        try:
            from sklearn.ensemble import RandomForestClassifier  # type: ignore[import-not-found]

            classifier = RandomForestClassifier(n_estimators=50, random_state=42)
            classifier.fit(list(X), list(y))
            self.model = classifier
            self._training_data = None
            logger.info("随机森林训练完成，样本数：%d", len(list(y)))
        except ImportError as exc:
            self.model = None
            self._training_data = (list(X), list(y))
            logger.warning("未安装 scikit-learn，无法训练模型，继续使用规则兜底：%s", exc)
        except (ValueError, TypeError) as exc:
            logger.warning("模型训练失败，继续使用规则兜底：%s", exc)

    def predict(self, X: List[Sequence[float]]) -> List[RockGrade]:
        """用途：批量推理围岩分级；模型不可用时返回空列表，调用方应改用 classify。"""
        if self.model is None:
            return []
        try:
            return [RockGrade(str(value)) for value in self.model.predict(list(X))]
        except Exception as exc:
            logger.warning("批量推理失败：%s", exc)
            return []


__all__ = ["DecisionEngine", "DEFAULT_RULES"]
