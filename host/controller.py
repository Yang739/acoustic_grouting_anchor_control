# -*- coding: utf-8 -*-
"""模块职责：GroutingController 装配配置/核心/HAL/数据层，驱动闭环 tick 并向观察者广播快照。

依赖：config、core、hal、data 四层；PySide6/pyqtgraph 绝不出现在本模块。
作者：寇豆码（Kou，工程师）。
关键约定：
    1. FSM 只产出指令，本控制器负责把指令翻译成硬件动作，绝不反向依赖 FSM 内部细节；
    2. 所有 HAL 异常一律在此捕获：FSM.process(TIMEOUT) → FAULT + log_event，绝不冒泡到 GUI/CLI；
    3. 每次检测循环都持久化样本、决策、段记录与事件；结束时写 end_ts 并导出 CSV；
    4. 观察者回调异常被隔离，单个界面组件出错不会中断闭环。
"""

from __future__ import annotations

import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional
from uuid import uuid4

from config import load_config, load_standard_table
from core.acoustic import AcousticProcessor
from core.decision import DecisionEngine
from core.fsm import GroutingFSM
from core.models import (
    AcousticFeatures,
    Command,
    CommandType,
    DecisionResult,
    FSMEvent,
    GroutingPlan,
    Judgement,
    RockGrade,
    RuntimeSnapshot,
    SegmentConfig,
    SystemState,
    ThresholdConfig,
)
from core.units import format_pressure_mpa, mpa_to_kpa
from data.repository import DataRepository
from hal.base import HardwareABC, HardwareError, create_hardware


class GroutingController:
    """闭环编排器：把纯逻辑 FSM 与硬件/算法/数据库装配成可运行系统。"""

    def __init__(self, config_path: str = "") -> None:
        """用途：按配置路径构造控制器；此时不连接硬件也不建库，需显式调用 initialize()。"""
        self.config: Dict = load_config(config_path if config_path else None)
        self._configure_logging()
        self._logger = logging.getLogger("grouting.controller")

        self.fsm: Optional[GroutingFSM] = None
        self.hardware: Optional[HardwareABC] = None
        self.processor: Optional[AcousticProcessor] = None
        self.decision: Optional[DecisionEngine] = None
        self.repository: Optional[DataRepository] = None

        self._plan: Optional[GroutingPlan] = None
        self._observers: List[Callable[[RuntimeSnapshot], None]] = []
        self._running: bool = False
        self._run_id: int = 0
        self.export_path: str = ""
        self._sample_duration_s: float = 0.1
        self._command_log: List[Command] = []
        self.last_samples: List[float] = []  # 最近一次采样的原始波形，供 GUI 显示
        self._last_features: Optional[AcousticFeatures] = None
        self._last_decision: Optional[DecisionResult] = None
        self._last_judgement: Optional[Judgement] = None
        self._last_snapshot: Optional[RuntimeSnapshot] = None

    # ---------- 初始化与配置 ----------

    def _configure_logging(self) -> None:
        """用途：按配置级别设置本模块日志器，同时输出到控制台与 logs/run.log。"""
        logger = logging.getLogger("grouting.controller")
        level_name = str(self.config["logging"]["level"]).upper()
        level = getattr(logging, level_name, logging.INFO)
        logger.setLevel(level)
        logger.propagate = False
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        if not logger.handlers:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)
            try:
                log_path = Path(str(self.config["logging"]["file"]))
                log_path.parent.mkdir(parents=True, exist_ok=True)
                file_handler = logging.FileHandler(log_path, encoding="utf-8")
                file_handler.setFormatter(formatter)
                logger.addHandler(file_handler)
            except OSError:
                # 日志目录不可写时仅保留控制台输出，不阻断闭环
                pass

    def _build_plan(self) -> GroutingPlan:
        """用途：把配置中的段列表与阈值转换成 GroutingPlan 数据对象。"""
        config_threshold = dict(self.config["acoustic"]["threshold"])
        threshold = ThresholdConfig(
            rms_gain_db_min=float(config_threshold.get("rms_gain_db_min", 1.5)),
            velocity_gain_pct_min=float(config_threshold.get("velocity_gain_pct_min", 5.0)),
            attenuation_drop_pct_min=float(config_threshold.get("attenuation_drop_pct_min", 10.0)),
            min_rules_passed=int(config_threshold.get("min_rules_passed", 2)),
            consecutive_pass_count=int(config_threshold.get("consecutive_pass_count", 3)),
            max_grout_seconds=float(config_threshold.get("max_grout_seconds", 30.0)),
            max_pressure_kpa=float(config_threshold.get("max_pressure_kpa", 400.0)),
        )
        segments: List[SegmentConfig] = []
        for item in self.config["plan"]["segments"]:
            if not bool(item.get("enabled", True)):
                continue
            segments.append(
                SegmentConfig(
                    segment_id=int(item["segment_id"]),
                    depth_mm=float(item["depth_mm"]),
                    valve_id=int(item["valve_id"]),
                    target_pressure_kpa=float(item["target_pressure_kpa"]),
                    grout_type=str(item.get("grout_type", "")),
                    enabled=True,
                )
            )
        if not segments:
            raise ValueError("配置中没有启用的注浆段，请检查 plan.segments")
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        return GroutingPlan(
            run_id=f"run-{timestamp}-{uuid4().hex[:6]}",
            strategy=str(self.config["plan"].get("strategy", "")),
            segments=segments,
            threshold=threshold,
        )

    def initialize(self) -> None:
        """用途：连接硬件、建库、设置声波基线并启动 FSM，使系统进入 PRE_SCAN。"""
        simulation_config = dict(self.config["simulation"])
        acoustic_config = dict(self.config["acoustic"])
        pressure_config = dict(self.config.get("pressure", {}) or {})
        grading_config = dict(self.config.get("grading", {}) or {})
        backend = str(self.config["hardware"]["backend"])

        plan = self._build_plan()
        self._plan = plan

        hardware = create_hardware(self.config)
        if not hardware.connect():
            raise HardwareError("硬件连接失败，请检查后端配置")
        self.hardware = hardware

        self.repository = DataRepository(str(self.config["database"]["path"]))
        self.repository.init_schema()
        self._run_id = self.repository.create_run(plan, backend)
        self.repository.log_event(
            self._run_id,
            "INFO",
            f"系统初始化完成：后端={backend}，段数={len(plan.segments)}，策略={plan.strategy}",
        )

        self.processor = AcousticProcessor(
            wavelet=str(acoustic_config.get("wavelet", "db4")),
            level=int(acoustic_config.get("denoise_level", 3)),
            base_velocity_m_s=float(simulation_config.get("base_velocity_m_s", 1800.0)),
        )
        # 配置边界：MPa → kPa 单点换算；标准表与判据以 dict 注入，核心层不读文件
        standard_table = load_standard_table(str(grading_config.get("standard_table_path", "")))
        criteria = dict(standard_table.criteria)
        config_criteria = grading_config.get("criteria")
        if isinstance(config_criteria, dict) and config_criteria:
            criteria.update(config_criteria)
        max_pressure_mpa = float(pressure_config.get("max_pressure_mpa", 0.4))
        max_pressure_kpa = mpa_to_kpa(max_pressure_mpa)
        grade_scheme = str(grading_config.get("grade_scheme", "legacy")).strip().lower() or "legacy"
        self.decision = DecisionEngine(
            rules={
                "max_pressure_kpa": max_pressure_kpa,
                "grade_scheme": grade_scheme,
                "standard_table": standard_table.grade_table,
                "criteria": criteria,
            }
        )
        self._logger.info(
            "决策引擎已装配：量程上限 %.2f MPa（%.0f kPa），分级方案=%s，标准表等级数=%d",
            max_pressure_mpa,
            max_pressure_kpa,
            grade_scheme,
            len(standard_table.grade_table),
        )

        # 基线：泵未启动、填充度为 0 的预扫描波形
        baseline_sample = hardware.sample_acoustic(
            self._sample_duration_s,
            float(simulation_config.get("sample_rate_hz", 10000)),
        )
        baseline_features = self.processor.extract_features(
            baseline_sample.samples,
            baseline_sample.sample_rate_hz,
            baseline_sample.segment_id,
        )
        self.processor.set_baseline(baseline_features)

        self.fsm = GroutingFSM(plan.threshold, on_command=self._on_command)
        self.fsm.start(plan)
        self._running = True
        self._logger.info("自动控制已启动，run_id=%d, run_uuid=%s", self._run_id, plan.run_id)
        self._notify(self._snapshot())

    # ---------- 观察者和指令 ----------

    def add_observer(self, callback: Callable[[RuntimeSnapshot], None]) -> None:
        """用途：注册快照观察者（CLI 打印或 GUI 刷新），回调接收 RuntimeSnapshot。"""
        self._observers.append(callback)

    def _notify(self, snapshot: RuntimeSnapshot) -> None:
        """用途：向全部观察者广播快照；单个观察者异常被隔离，不影响闭环。"""
        self._last_snapshot = snapshot
        for observer in self._observers:
            try:
                observer(snapshot)
            except Exception as exc:  # 观察者可能是 GUI，出错不能中断控制循环
                self._logger.warning("观察者回调异常：%s", exc)

    def _on_command(self, command: Command) -> None:
        """用途：FSM 指令回调，只记录诊断日志；实际执行走 process 返回值的 _apply。"""
        self._command_log.append(command)

    def _apply(self, commands: List[Command]) -> None:
        """用途：把 FSM 指令翻译成硬件动作；硬件异常在此捕获并转 FAULT。"""
        for command in commands:
            try:
                self._handle_command(command)
            except HardwareError as exc:
                self._handle_hardware_error(exc)
                break
            except Exception as exc:
                self._logger.exception("执行指令 %s 失败：%s", command.type, exc)
                self._handle_hardware_error(HardwareError(f"执行指令失败：{exc}"))
                break

    def _handle_command(self, command: Command) -> None:
        """用途：按 CommandType 分派单条指令到硬件或检测循环。"""
        if self.hardware is None or self.fsm is None or self.repository is None:
            return
        params = dict(command.params or {})
        if command.type == CommandType.MOVE_MOTOR:
            position = float(params.get("position_mm", 0.0))
            if not self.hardware.move_motor_to(position):
                raise HardwareError("电机对位失败")
            self.repository.log_event(self._run_id, "INFO", f"电机移动到 {position:g} mm")
            # 对位完成事件会产出"开阀+开泵+采样"，必须继续执行，否则填充度不会增长
            aligned_commands = self.fsm.process(
                FSMEvent.ALIGNED,
                {"position": self.hardware.get_status().motor_position_mm},
            )
            self._apply(aligned_commands)
        elif command.type == CommandType.SET_VALVE:
            segment_id = int(params.get("segment_id", 0))
            open_flag = bool(params.get("open", False))
            if not self.hardware.set_valve(segment_id, open_flag):
                raise HardwareError(f"阀门 {segment_id} 操作失败")
            self.repository.log_event(
                self._run_id,
                "INFO",
                f"第 {segment_id} 段阀门{'打开' if open_flag else '关闭'}",
            )
        elif command.type == CommandType.SET_PUMP:
            on_flag = bool(params.get("on", False))
            pressure = float(params.get("pressure_kpa", 0.0))
            if not self.hardware.set_pump(on_flag, pressure):
                raise HardwareError("注浆泵操作失败")
            self.repository.log_event(
                self._run_id,
                "INFO",
                f"注浆泵{'启动' if on_flag else '停止'}，目标压力 {pressure:g} kPa（{format_pressure_mpa(pressure)}）",
            )
        elif command.type == CommandType.SAMPLE_ACOUSTIC:
            self._detect_cycle()
        elif command.type == CommandType.SWITCH_SEGMENT:
            self.repository.log_event(
                self._run_id,
                "INFO",
                f"切换到第 {int(params.get('segment_id', 0))} 段",
            )
        elif command.type == CommandType.FINISH:
            self._running = False
            self._logger.info("收到 FINISH 指令：%s", params.get("reason", ""))
        elif command.type == CommandType.ALARM:
            self.repository.log_event(
                self._run_id,
                "ERROR",
                f"告警：{params.get('reason', '未知原因')}",
            )
            self._logger.error("ALARM：%s", params.get("reason", ""))

    def _handle_hardware_error(self, error: HardwareError) -> None:
        """用途：硬件/执行异常统一降级的最后一道防线：转 FAULT 并落库，绝不向上抛出。"""
        self._logger.error("硬件异常：%s", error)
        if self.repository is not None and self._run_id:
            self.repository.log_event(self._run_id, "ERROR", str(error))
        if self.fsm is not None and self.fsm.state != SystemState.FAULT:
            try:
                commands = self.fsm.process(FSMEvent.TIMEOUT, {"reason": str(error)})
                self._apply(commands)
            except Exception as exc:  # 兜底中的兜底：保证不再抛错
                self._logger.error("故障转移失败：%s", exc)
        self._running = False

    # ---------- 闭环驱动 ----------

    def _current_segment(self) -> SegmentConfig:
        """用途：取得 FSM 当前段配置，越界时返回安全空配置。"""
        if self._plan is None or not self._plan.segments or self.fsm is None:
            return SegmentConfig()
        index = min(max(self.fsm.current_segment_index, 0), len(self._plan.segments) - 1)
        return self._plan.segments[index]

    def _sample_rate(self) -> float:
        """用途：读取仿真/真机采样率（Hz）。"""
        return float(self.config["simulation"].get("sample_rate_hz", 10000))

    def _capture_features(self, segment_id: int) -> AcousticFeatures:
        """用途：采样一次声波并提取特征（不做判定、不落库），供预扫描与判识阶段使用。"""
        if self.hardware is None or self.processor is None:
            return AcousticFeatures()
        sample = self.hardware.sample_acoustic(self._sample_duration_s, self._sample_rate())
        features = self.processor.extract_features(
            sample.samples, sample.sample_rate_hz, segment_id
        )
        self._last_features = features
        return features

    def _detect_cycle(self) -> None:
        """用途：一次完整的"采样→去噪→特征→分级→建议→判定→落库→通知"检测循环。"""
        if (
            self.hardware is None
            or self.processor is None
            or self.decision is None
            or self.repository is None
            or self.fsm is None
            or self._plan is None
        ):
            return
        segment = self._current_segment()
        sample = self.hardware.sample_acoustic(self._sample_duration_s, self._sample_rate())
        self.last_samples = list(sample.samples)
        features = self.processor.extract_features(
            sample.samples, sample.sample_rate_hz, segment.segment_id
        )
        judgement = self.processor.judge(features, self._plan.threshold)
        grade = self.decision.classify(features)
        result = self.decision.advise(features, grade, segment)

        self._last_features = features
        self._last_decision = result
        self._last_judgement = judgement

        self.repository.insert_sample(self._run_id, segment.segment_id, sample, features)
        self.repository.insert_decision(self._run_id, segment.segment_id, result)
        self.repository.log_event(
            self._run_id,
            "INFO",
            f"第 {segment.segment_id} 段判定{'达标' if judgement.passed else '未达标'}，"
            f"置信度 {judgement.confidence:.2f}，分级 {grade.value}",
        )

        commands = self.fsm.process(
            FSMEvent.JUDGEMENT,
            {
                "features": features,
                "grade": grade,
                "advice": result,
                "judgement": judgement,
                "pressure_kpa": self.hardware.read_pressure(),
            },
        )
        record = next(
            (record for record in self.fsm.records if record.segment_id == segment.segment_id),
            None,
        )
        if record is not None:
            self.repository.upsert_segment(self._run_id, record)
        # 达标后 FSM 可能要求停泵/结束，必须继续执行这些派生指令
        self._apply(commands)

    def _snapshot(self) -> RuntimeSnapshot:
        """用途：汇总 FSM 状态、最新特征/决策与真实压力，生成观察者快照。"""
        if self.fsm is None:
            return RuntimeSnapshot(message="控制器尚未初始化")
        snapshot = self.fsm.snapshot()
        snapshot.features = self._last_features
        if self._last_decision is not None:
            snapshot.grade = self._last_decision.grade
            snapshot.advice = self._last_decision.advice
        if self.hardware is not None:
            snapshot.pressure_kpa = self.hardware.read_pressure()
        return snapshot

    def step(self) -> RuntimeSnapshot:
        """用途：推进闭环一个逻辑 tick；任何异常都在内部降级为 FAULT，不向上抛出。"""
        if self.fsm is None:
            return RuntimeSnapshot(message="控制器尚未初始化")
        if not self._running or self.fsm.is_finished():
            return self._snapshot()

        state = self.fsm.state
        try:
            if state == SystemState.PRE_SCAN:
                features = self._capture_features(self._current_segment().segment_id)
                commands = self.fsm.process(FSMEvent.SCAN_DONE, {"features": features})
            elif state == SystemState.IDENTIFY:
                features = self._last_features or self._capture_features(
                    self._current_segment().segment_id
                )
                grade = self.decision.classify(features) if self.decision else RockGrade.UNKNOWN
                result = (
                    self.decision.advise(features, grade, self._current_segment())
                    if self.decision
                    else DecisionResult()
                )
                self._last_decision = result
                commands = self.fsm.process(
                    FSMEvent.FEATURES_READY,
                    {"features": features, "grade": grade, "advice": result},
                )
            elif state in (
                SystemState.ALIGN,
                SystemState.GROUTING,
                SystemState.DETECTING,
                SystemState.JUDGING,
            ):
                if state == SystemState.ALIGN:
                    status = self.hardware.get_status() if self.hardware else None
                    commands = self.fsm.process(
                        FSMEvent.ALIGNED,
                        {"position": status.motor_position_mm if status else 0.0},
                    )
                else:
                    commands = self.fsm.process(
                        FSMEvent.GROUT_TICK, {"elapsed_s": self._sample_duration_s}
                    )
            elif state == SystemState.SWITCHING:
                commands = self.fsm.process(
                    "SWITCH_SEGMENT",
                    {"segment_id": self._plan.segments[self.fsm.current_segment_index + 1].segment_id}
                    if self._plan
                    and self.fsm.current_segment_index + 1 < len(self._plan.segments)
                    else {},
                )
            else:
                commands = []
                self._running = False
            self._apply(commands)
        except HardwareError as exc:
            self._handle_hardware_error(exc)
        except Exception as exc:
            self._logger.exception("自动控制步骤异常：%s", exc)
            self._handle_hardware_error(HardwareError(f"自动控制异常：{exc}"))

        snapshot = self._snapshot()
        self._notify(snapshot)
        return snapshot

    def run(self, max_seconds: float = 60.0) -> None:
        """用途：持续调用 step() 直到闭环结束、超时或人工停止，随后收尾落库并导出 CSV。"""
        if self.fsm is None:
            self._logger.warning("控制器未初始化，run() 直接返回")
            return
        start_time = time.monotonic()
        while self._running and not self.fsm.is_finished():
            if max_seconds > 0 and (time.monotonic() - start_time) > max_seconds:
                self._logger.warning("达到最大运行时间 %.1fs，自动停止", max_seconds)
                self.stop()
                break
            self.step()
        self._finalize()

    def _finalize(self) -> None:
        """用途：闭环结束后把段记录最终状态写入数据库、关闭 run 并导出 CSV。"""
        if self.repository is None or self.fsm is None or not self._run_id:
            return
        for record in self.fsm.records:
            self.repository.upsert_segment(self._run_id, record)
        self.repository.finish_run(self._run_id)
        self.repository.log_event(
            self._run_id,
            "INFO",
            f"闭环结束，最终状态={self.fsm.state.value}，样本数={self.repository.count_samples(self._run_id)}",
        )
        db_directory = Path(str(self.config["database"]["path"])).parent
        csv_path = db_directory / f"export_run_{self._run_id}.csv"
        self.export_path = self.repository.export_csv(self._run_id, str(csv_path))
        self._logger.info("数据已导出：%s", self.export_path)

    def stop(self) -> None:
        """用途：人工停止闭环，安全停泵并让 FSM 走 STOP → COMPLETED。"""
        self._running = False
        if self.hardware is not None:
            try:
                self.hardware.set_pump(False)
            except HardwareError as exc:
                self._logger.warning("停泵失败：%s", exc)
        if self.fsm is not None and not self.fsm.is_finished():
            try:
                self._apply(self.fsm.process(FSMEvent.STOP, {}))
            except Exception as exc:
                self._logger.error("STOP 处理失败：%s", exc)

    def set_manual_command(self, cmd: Command) -> None:
        """用途：人工接管并立即执行一条指令（供 GUI 手动模式调用）。"""
        if self.fsm is None:
            return
        try:
            self._apply(self.fsm.process(FSMEvent.MANUAL_OVERRIDE, {}))
            self._apply([cmd])
        except Exception as exc:
            self._handle_hardware_error(HardwareError(f"手动指令失败：{exc}"))

    @property
    def run_id(self) -> int:
        """用途：返回当前运行的数据库 run_id（初始化前为 0）。"""
        return self._run_id

    @property
    def is_running(self) -> bool:
        """用途：返回闭环是否仍在运行。"""
        return self._running

    @property
    def last_snapshot(self) -> Optional[RuntimeSnapshot]:
        """用途：返回最近一次广播的快照，便于 GUI 首次绘制。"""
        return self._last_snapshot


__all__ = ["GroutingController"]
