# -*- coding: utf-8 -*-
"""模块职责：SQLite 数据仓储，所有写库操作的唯一入口，支持建表/写入/查询/CSV 导出。

依赖：标准库 sqlite3 / csv / json / pathlib；data/schema.sql；core.models（数据契约）。
作者：寇豆码（Kou，工程师）。
关键约定：
    1. 所有 SQL 均参数化；PRAGMA foreign_keys=ON；WAL 模式提升并发读性能；
    2. 时间戳统一 ISO 8601 UTC（直接复用 core.models.utc_now_iso）；
    3. 对外只暴露业务方法，不暴露 cursor；波形以降采样 JSON 存储（最多 200 点）；
    4. 数据库路径由配置解析为绝对路径，父目录不存在时自动创建。
"""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.models import (
    AcousticFeatures,
    AcousticSample,
    DecisionResult,
    GroutingPlan,
    SegmentRecord,
    utc_now_iso,
)

# 波形降采样后最多保留的点数，避免 CSV/DB 过大
MAX_WAVE_POINTS: int = 200

SCHEMA_PATH: Path = Path(__file__).resolve().parent / "schema.sql"


class DataRepository:
    """数据仓储：封装 runs/segments/samples/decisions/events 五张表的读写。"""

    def __init__(self, db_path: str) -> None:
        """用途：构造仓储并连接数据库；自动创建父目录并打开外键约束与 WAL 模式。"""
        self.db_path: str = str(db_path)
        parent = Path(self.db_path).parent
        if str(parent):
            parent.mkdir(parents=True, exist_ok=True)
        self.conn: sqlite3.Connection = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.commit()

    def init_schema(self) -> None:
        """用途：执行 schema.sql 建表（IF NOT EXISTS，可重复调用）。"""
        with SCHEMA_PATH.open("r", encoding="utf-8") as handle:
            schema = handle.read()
        self.conn.executescript(schema)
        self.conn.commit()

    def create_run(self, plan: GroutingPlan, backend: str) -> int:
        """用途：插入 runs 记录及全部段初始记录，返回自增 run_id。"""
        cursor = self.conn.execute(
            """
            INSERT INTO runs (run_uuid, started_at, strategy, backend, segment_count, note)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                plan.run_id,
                utc_now_iso(),
                plan.strategy,
                str(backend),
                len(plan.segments),
                "",
            ),
        )
        run_id = int(cursor.lastrowid)
        for segment in plan.segments:
            self.conn.execute(
                """
                INSERT INTO segments (run_id, segment_id, status, depth_mm, valve_id,
                                      target_pressure_kpa, grout_type)
                VALUES (?, ?, 'PENDING', ?, ?, ?, ?)
                """,
                (
                    run_id,
                    segment.segment_id,
                    segment.depth_mm,
                    segment.valve_id,
                    segment.target_pressure_kpa,
                    segment.grout_type,
                ),
            )
        self.conn.commit()
        return run_id

    def finish_run(self, run_id: int) -> None:
        """用途：写入运行结束时间（ISO 8601 UTC），标记闭环完成。"""
        self.conn.execute(
            "UPDATE runs SET end_ts = ? WHERE run_id = ?",
            (utc_now_iso(), int(run_id)),
        )
        self.conn.commit()

    def insert_sample(
        self,
        run_id: int,
        segment_id: int,
        sample: AcousticSample,
        features: AcousticFeatures,
    ) -> int:
        """用途：插入一条声波样本及其特征，返回自增样本 id。"""
        cursor = self.conn.execute(
            """
            INSERT INTO acoustic_samples (
                run_id, segment_id, ts, sample_rate_hz, rms, peak,
                dominant_freq_hz, velocity_m_s, attenuation_db,
                reflection_coeff, snr_db, waveform
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(run_id),
                int(segment_id),
                sample.timestamp or utc_now_iso(),
                float(sample.sample_rate_hz),
                float(features.rms),
                float(features.peak),
                float(features.dominant_freq_hz),
                float(features.velocity_m_s),
                float(features.attenuation_db),
                float(features.reflection_coeff),
                float(features.snr_db),
                json.dumps(self._downsample(sample.samples), ensure_ascii=False),
            ),
        )
        self.conn.commit()
        return int(cursor.lastrowid)

    def insert_decision(
        self,
        run_id: int,
        segment_id: int,
        result: DecisionResult,
    ) -> int:
        """用途：插入一条决策结果（分级/建议/压力/告警），返回自增 id。"""
        cursor = self.conn.execute(
            """
            INSERT INTO decisions (run_id, segment_id, ts, grade, advice,
                                   pressure_kpa, need_more, warning)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(run_id),
                int(segment_id),
                utc_now_iso(),
                result.grade.value if hasattr(result.grade, "value") else str(result.grade),
                result.advice,
                float(result.pressure_kpa),
                1 if result.need_more else 0,
                result.warning,
            ),
        )
        self.conn.commit()
        return int(cursor.lastrowid)

    def upsert_segment(self, run_id: int, record: SegmentRecord) -> None:
        """用途：按 (run_id, segment_id) 更新段记录；不存在时插入，保证幂等。"""
        judgement = record.judgement
        status_value = record.status.value if hasattr(record.status, "value") else str(record.status)
        cursor = self.conn.execute(
            """
            UPDATE segments
               SET status = ?, started_at = ?, ended_at = ?, retries = ?,
                   judgement_passed = ?, judgement_confidence = ?, judgement_reasons = ?
             WHERE run_id = ? AND segment_id = ?
            """,
            (
                status_value,
                record.started_at,
                record.ended_at,
                int(record.retries),
                1 if judgement.passed else 0,
                float(judgement.confidence),
                json.dumps(list(judgement.reasons), ensure_ascii=False),
                int(run_id),
                int(record.segment_id),
            ),
        )
        if cursor.rowcount == 0:
            self.conn.execute(
                """
                INSERT INTO segments (run_id, segment_id, status, started_at, ended_at,
                                      retries, judgement_passed, judgement_confidence,
                                      judgement_reasons)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(run_id),
                    int(record.segment_id),
                    status_value,
                    record.started_at,
                    record.ended_at,
                    int(record.retries),
                    1 if judgement.passed else 0,
                    float(judgement.confidence),
                    json.dumps(list(judgement.reasons), ensure_ascii=False),
                ),
            )
        self.conn.commit()

    def log_event(self, run_id: int, level: str, message: str) -> None:
        """用途：写入一条运行事件日志（INFO/WARN/ERROR）。"""
        self.conn.execute(
            "INSERT INTO events (run_id, ts, level, message) VALUES (?, ?, ?, ?)",
            (int(run_id), utc_now_iso(), str(level).upper(), str(message)),
        )
        self.conn.commit()

    def get_run(self, run_id: int) -> Optional[Dict[str, Any]]:
        """用途：按 run_id 查询一次运行的元信息，不存在时返回 None。"""
        cursor = self.conn.execute("SELECT * FROM runs WHERE run_id = ?", (int(run_id),))
        row = cursor.fetchone()
        return dict(row) if row is not None else None

    def get_segments(self, run_id: int) -> List[Dict[str, Any]]:
        """用途：查询一次运行内全部段记录，按段号排序。"""
        cursor = self.conn.execute(
            "SELECT * FROM segments WHERE run_id = ? ORDER BY segment_id",
            (int(run_id),),
        )
        return [dict(row) for row in cursor.fetchall()]

    def count_samples(self, run_id: int) -> int:
        """用途：统计某次运行的声波样本数。"""
        cursor = self.conn.execute(
            "SELECT COUNT(*) AS total FROM acoustic_samples WHERE run_id = ?",
            (int(run_id),),
        )
        row = cursor.fetchone()
        return int(row["total"]) if row is not None else 0

    def export_csv(self, run_id: int, out_path: str) -> str:
        """用途：把某次运行的样本与特征导出为 UTF-8 CSV，返回绝对路径。"""
        output = Path(out_path)
        if not output.is_absolute():
            output = Path(self.db_path).parent / output
        output.parent.mkdir(parents=True, exist_ok=True)

        cursor = self.conn.execute(
            """
            SELECT s.id, s.run_id, s.segment_id, s.ts, s.sample_rate_hz,
                   s.rms, s.peak, s.dominant_freq_hz, s.velocity_m_s,
                   s.attenuation_db, s.reflection_coeff, s.snr_db, s.waveform
              FROM acoustic_samples s
             WHERE s.run_id = ?
             ORDER BY s.id
            """,
            (int(run_id),),
        )
        rows = cursor.fetchall()
        fieldnames = [
            "id", "run_id", "segment_id", "ts", "sample_rate_hz",
            "rms", "peak", "dominant_freq_hz", "velocity_m_s",
            "attenuation_db", "reflection_coeff", "snr_db", "waveform",
        ]
        with output.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row[key] for key in fieldnames})
        return str(output.resolve())

    def close(self) -> None:
        """用途：提交未完成事务并关闭数据库连接。"""
        self.conn.commit()
        self.conn.close()

    @staticmethod
    def _downsample(samples: List[float]) -> List[float]:
        """用途：等间隔抽取最多 MAX_WAVE_POINTS 个波形点，保持端点。"""
        values = [float(value) for value in samples]
        if len(values) <= MAX_WAVE_POINTS:
            return values
        step = len(values) / float(MAX_WAVE_POINTS)
        picked = [values[min(len(values) - 1, int(index * step))] for index in range(MAX_WAVE_POINTS)]
        picked[-1] = values[-1]
        return picked


__all__ = ["DataRepository", "MAX_WAVE_POINTS"]
