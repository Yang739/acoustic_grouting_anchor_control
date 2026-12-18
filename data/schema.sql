-- 模块职责：SQLite 建表语句，定义 runs / segments / acoustic_samples / decisions / events 五张表。
-- 依赖：SQLite 3（标准库 sqlite3）。
-- 作者：寇豆码（Kou，工程师）。
-- 关键约定：
--   1. 所有时间戳列存 ISO 8601 UTC 字符串；
--   2. 子表通过 run_id 外键引用 runs(run_id)，并带 ON DELETE CASCADE；
--   3. 单位：深度/位置 mm、压力 kPa、时间 s、频率 Hz、声速 m/s；
--   4. waveform 列存降采样后的 JSON 数组字符串，避免单条记录过大。

PRAGMA foreign_keys = ON;

-- 一次完整运行（闭环）的元信息
CREATE TABLE IF NOT EXISTS runs (
    run_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    run_uuid      TEXT    NOT NULL UNIQUE,
    started_at    TEXT    NOT NULL,
    end_ts        TEXT,
    strategy      TEXT    NOT NULL DEFAULT '',
    backend       TEXT    NOT NULL DEFAULT 'simulated',
    segment_count INTEGER NOT NULL DEFAULT 0,
    note          TEXT    NOT NULL DEFAULT ''
);

-- 每段注浆的执行记录（一个 run 内 segment_id 唯一）
CREATE TABLE IF NOT EXISTS segments (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    segment_id          INTEGER NOT NULL,
    status              TEXT    NOT NULL DEFAULT 'PENDING',
    depth_mm            REAL    NOT NULL DEFAULT 0,
    valve_id            INTEGER NOT NULL DEFAULT 0,
    target_pressure_kpa REAL    NOT NULL DEFAULT 0,
    grout_type          TEXT    NOT NULL DEFAULT '',
    started_at          TEXT,
    ended_at            TEXT,
    retries             INTEGER NOT NULL DEFAULT 0,
    judgement_passed    INTEGER NOT NULL DEFAULT 0,
    judgement_confidence REAL   NOT NULL DEFAULT 0,
    judgement_reasons   TEXT    NOT NULL DEFAULT '[]',
    UNIQUE(run_id, segment_id)
);

-- 声波样本及其多模态特征（降采样波形以 JSON 存储）
CREATE TABLE IF NOT EXISTS acoustic_samples (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id           INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    segment_id       INTEGER NOT NULL,
    ts               TEXT    NOT NULL,
    sample_rate_hz   REAL    NOT NULL DEFAULT 0,
    rms              REAL    NOT NULL DEFAULT 0,
    peak             REAL    NOT NULL DEFAULT 0,
    dominant_freq_hz REAL    NOT NULL DEFAULT 0,
    velocity_m_s     REAL    NOT NULL DEFAULT 0,
    attenuation_db   REAL    NOT NULL DEFAULT 0,
    reflection_coeff REAL    NOT NULL DEFAULT 0,
    snr_db           REAL    NOT NULL DEFAULT 0,
    waveform         TEXT    NOT NULL DEFAULT '[]'
);

-- 决策引擎输出：分级、建议、建议压力与告警
CREATE TABLE IF NOT EXISTS decisions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    segment_id   INTEGER NOT NULL,
    ts           TEXT    NOT NULL,
    grade        TEXT    NOT NULL DEFAULT 'UNKNOWN',
    advice       TEXT    NOT NULL DEFAULT '',
    pressure_kpa REAL    NOT NULL DEFAULT 0,
    need_more    INTEGER NOT NULL DEFAULT 0,
    warning      TEXT    NOT NULL DEFAULT ''
);

-- 运行事件日志（INFO/WARN/ERROR 与中文说明）
CREATE TABLE IF NOT EXISTS events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id  INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    ts      TEXT    NOT NULL,
    level   TEXT    NOT NULL DEFAULT 'INFO',
    message TEXT    NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_samples_run_seg ON acoustic_samples(run_id, segment_id);
CREATE INDEX IF NOT EXISTS idx_decisions_run_seg ON decisions(run_id, segment_id);
CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id);
CREATE INDEX IF NOT EXISTS idx_segments_run ON segments(run_id);
