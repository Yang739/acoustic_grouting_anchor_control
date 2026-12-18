# -*- coding: utf-8 -*-
"""模块职责：端到端集成测试——无 GUI、无串口、无网络跑完 3 段闭环并校验数据库落库。

依赖：pytest、json/pathlib、host.controller、core.models、config.settings。
作者：寇豆码（Kou，工程师）。
关键约定：固定 seed=42、3 段、墙钟时间 < 15 秒；不依赖真实硬件与网络。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from config.settings import DEFAULT_CONFIG, deep_merge
from core.models import RuntimeSnapshot, SystemState
from host.controller import GroutingController


def write_test_config(tmp_path: Path, name: str = "settings.json") -> str:
    """用途：写一份基于默认值、指向临时库的测试配置，返回路径字符串。"""
    config: Dict[str, Any] = deep_merge(DEFAULT_CONFIG, {})
    config["simulation"]["seed"] = 42
    config["simulation"]["fill_seconds"] = 1.5
    config["simulation"]["noise_amplitude"] = 0.02
    config["acoustic"]["threshold"]["consecutive_pass_count"] = 2
    config["database"]["path"] = str(tmp_path / "data" / f"grouting_{name}.db")
    config["logging"]["file"] = str(tmp_path / "logs" / "run.log")
    config["logging"]["level"] = "WARNING"
    config_path = tmp_path / name
    config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    return str(config_path)


def run_closed_loop(tmp_path: Path) -> GroutingController:
    """用途：初始化并跑完 3 段闭环，返回控制器供断言。"""
    controller = GroutingController(config_path=write_test_config(tmp_path))
    controller.initialize()
    controller.run(max_seconds=12.0)
    return controller


def test_three_segment_closed_loop_and_persistence(tmp_path: Path) -> None:
    """端到端：3 段自动切换、状态 COMPLETED、样本/决策/段记录/CSV 全部落库。"""
    snapshots: list[RuntimeSnapshot] = []
    controller = GroutingController(config_path=write_test_config(tmp_path))
    controller.add_observer(snapshots.append)
    controller.initialize()
    controller.run(max_seconds=12.0)

    assert controller.fsm is not None
    assert controller.fsm.state == SystemState.COMPLETED
    assert controller.fsm.is_finished() is True
    assert controller.fsm.current_segment_index == 2
    assert len(controller.fsm.records) == 3

    repository = controller.repository
    assert repository is not None
    run = repository.get_run(controller.run_id)
    assert run is not None and run["end_ts"] is not None
    assert run["backend"] == "simulated"
    assert run["segment_count"] == 3

    segments = repository.get_segments(controller.run_id)
    assert len(segments) == 3
    assert {segment["segment_id"] for segment in segments} == {1, 2, 3}
    for segment in segments:
        assert segment["judgement_passed"] == 1
        assert segment["status"] in ("PASS", "DONE")
        assert segment["ended_at"]

    sample_count = repository.count_samples(controller.run_id)
    assert sample_count >= 3
    decision_count = repository.conn.execute(
        "SELECT COUNT(*) AS total FROM decisions WHERE run_id = ?", (controller.run_id,)
    ).fetchone()["total"]
    assert decision_count >= sample_count
    event_count = repository.conn.execute(
        "SELECT COUNT(*) AS total FROM events WHERE run_id = ?", (controller.run_id,)
    ).fetchone()["total"]
    assert event_count > 0

    assert controller.export_path
    assert Path(controller.export_path).is_file()
    assert snapshots
    assert snapshots[-1].state == SystemState.COMPLETED
    repository.close()


def test_deterministic_sample_count(tmp_path: Path) -> None:
    """确定性：固定 seed=42 时两次运行的样本数一致，QA 不会偶发失败。"""
    first_dir = tmp_path / "run_a"
    second_dir = tmp_path / "run_b"
    first_dir.mkdir()
    second_dir.mkdir()

    first = run_closed_loop(first_dir)
    second = run_closed_loop(second_dir)
    assert first.repository is not None and second.repository is not None
    assert first.repository.count_samples(first.run_id) == second.repository.count_samples(second.run_id)
    assert first.fsm is not None and second.fsm is not None
    assert first.fsm.state == second.fsm.state == SystemState.COMPLETED
    first.repository.close()
    second.repository.close()


if __name__ == "__main__":  # 便于学生直接 python tests/test_integration.py
    raise SystemExit(pytest.main([__file__]))
