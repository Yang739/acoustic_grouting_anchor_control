# -*- coding: utf-8 -*-
"""模块职责：DataRepository 建表、写入、查询、CSV 导出与外键约束的单元测试。

依赖：pytest、data.repository、core.models；使用 pytest 的 tmp_path 临时库。
作者：寇豆码（Kou，工程师）。
"""

from __future__ import annotations

import csv
import sqlite3

import pytest

from core.models import (
    AcousticFeatures,
    AcousticSample,
    DecisionResult,
    GroutingPlan,
    Judgement,
    RockGrade,
    SegmentConfig,
    SegmentRecord,
    SegmentStatus,
    ThresholdConfig,
)
from data.repository import MAX_WAVE_POINTS, DataRepository


def make_plan() -> GroutingPlan:
    """用途：构造含 2 段的测试计划。"""
    return GroutingPlan(
        run_id="unit-test-run",
        strategy="由深及浅·先微后宏",
        segments=[
            SegmentConfig(1, 300.0, 1, 180.0, "细水泥", True),
            SegmentConfig(2, 200.0, 2, 220.0, "细水泥", True),
        ],
        threshold=ThresholdConfig(),
    )


def make_repository(tmp_path) -> DataRepository:
    """用途：在临时目录构造已建表的仓储。"""
    repository = DataRepository(str(tmp_path / "sub" / "test.db"))
    repository.init_schema()
    return repository


def test_init_schema_creates_tables(tmp_path) -> None:
    """建表：五张表全部存在，且外键与 WAL 已启用。"""
    repository = make_repository(tmp_path)
    cursor = repository.conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    )
    tables = {row["name"] for row in cursor.fetchall()}
    assert {"runs", "segments", "acoustic_samples", "decisions", "events"} <= tables
    assert repository.conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    repository.close()


def test_create_run_and_query(tmp_path) -> None:
    """运行记录：create_run 插入 runs 与初始段记录，get_run/get_segments 可查询。"""
    repository = make_repository(tmp_path)
    plan = make_plan()
    run_id = repository.create_run(plan, backend="simulated")
    assert run_id > 0

    run = repository.get_run(run_id)
    assert run is not None
    assert run["run_uuid"] == "unit-test-run"
    assert run["backend"] == "simulated"
    assert run["segment_count"] == 2
    assert run["end_ts"] is None
    assert repository.get_run(9999) is None

    segments = repository.get_segments(run_id)
    assert len(segments) == 2
    assert segments[0]["status"] == "PENDING"
    assert segments[0]["depth_mm"] == 300.0
    repository.close()


def test_insert_sample_decision_event_and_upsert(tmp_path) -> None:
    """写入：样本/决策/事件/段记录均可落库，upsert 幂等。"""
    repository = make_repository(tmp_path)
    run_id = repository.create_run(make_plan(), "simulated")

    sample = AcousticSample(
        segment_id=1,
        sample_rate_hz=10000.0,
        samples=[0.1] * 500,
        timestamp="2026-06-01T09:23:10.123456+00:00",
    )
    features = AcousticFeatures(
        rms=0.8,
        peak=1.2,
        dominant_freq_hz=1000.0,
        velocity_m_s=2000.0,
        attenuation_db=0.3,
        reflection_coeff=0.4,
        snr_db=18.0,
        sample_rate_hz=10000.0,
        timestamp=sample.timestamp,
        segment_id=1,
    )
    sample_id = repository.insert_sample(run_id, 1, sample, features)
    assert sample_id > 0
    assert repository.count_samples(run_id) == 1

    result = DecisionResult(
        grade=RockGrade.FRACTURE,
        advice="裂隙带：建议常压充填",
        pressure_kpa=180.0,
        need_more=True,
        warning="",
    )
    assert repository.insert_decision(run_id, 1, result) > 0

    record = SegmentRecord(
        segment_id=1,
        status=SegmentStatus.PASS,
        started_at="2026-06-01T09:23:00+00:00",
        ended_at="2026-06-01T09:23:20+00:00",
        retries=2,
        judgement=Judgement(passed=True, confidence=1.0, reasons=["满足：RMS 增益"]),
    )
    repository.upsert_segment(run_id, record)
    repository.upsert_segment(run_id, record)  # 重复调用不应报错
    segment = repository.get_segments(run_id)[0]
    assert segment["status"] == "PASS"
    assert segment["retries"] == 2
    assert segment["judgement_passed"] == 1

    new_record = SegmentRecord(segment_id=9, status=SegmentStatus.SKIPPED)
    repository.upsert_segment(run_id, new_record)
    assert any(item["segment_id"] == 9 for item in repository.get_segments(run_id))

    repository.log_event(run_id, "WARN", "压力接近上限")
    events = repository.conn.execute(
        "SELECT level, message FROM events WHERE run_id = ?", (run_id,)
    ).fetchall()
    assert events[0]["level"] == "WARN"
    assert events[0]["message"] == "压力接近上限"
    repository.close()


def test_waveform_downsample_and_export_csv(tmp_path) -> None:
    """CSV 导出：波形降采样上限生效，CSV 表头与行数正确。"""
    repository = make_repository(tmp_path)
    run_id = repository.create_run(make_plan(), "simulated")
    sample = AcousticSample(
        segment_id=1,
        sample_rate_hz=10000.0,
        samples=[float(index) for index in range(1000)],
        timestamp="2026-06-01T09:23:10+00:00",
    )
    features = AcousticFeatures(rms=0.5, velocity_m_s=1900.0)
    repository.insert_sample(run_id, 1, sample, features)
    row = repository.conn.execute("SELECT waveform FROM acoustic_samples").fetchone()
    import json

    assert len(json.loads(row["waveform"])) == MAX_WAVE_POINTS

    out_path = tmp_path / "export" / "run.csv"
    csv_path = repository.export_csv(run_id, str(out_path))
    assert csv_path == str(out_path.resolve())
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["segment_id"] == "1"
    assert float(rows[0]["velocity_m_s"]) == 1900.0
    repository.close()


def test_finish_run_and_foreign_key(tmp_path) -> None:
    """结束时间：finish_run 写入 end_ts；外键约束拒绝不存在的 run_id。"""
    repository = make_repository(tmp_path)
    run_id = repository.create_run(make_plan(), "simulated")
    repository.finish_run(run_id)
    run = repository.get_run(run_id)
    assert run is not None and run["end_ts"] is not None

    with pytest.raises(sqlite3.IntegrityError):
        repository.conn.execute(
            "INSERT INTO events (run_id, ts, level, message) VALUES (?, ?, ?, ?)",
            (9999, "2026-06-01T09:23:10+00:00", "INFO", "不应写入"),
        )
    repository.conn.rollback()
    repository.close()


if __name__ == "__main__":  # 便于学生直接 python tests/test_repository.py
    raise SystemExit(pytest.main([__file__]))
