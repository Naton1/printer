"""Unified agent_runs table — single header row per agent run across the system.

Migrates every run type (cycles, watcher_checks, dreams, dream_screens,
running_memory_history, ops_runs) to share a canonical header in `agent_runs`.
Domain tables are reduced to their type-specific extension columns.  SQL views
(`*_full`) expose the joined shape so reader code accesses the same column names
as before.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=46,
    description="Add unified agent_runs table; backfill, drop duplicate columns, add views",
    sql="""\
-- 1. Create the unified header table.
CREATE TABLE IF NOT EXISTS agent_runs (
    id TEXT PRIMARY KEY,
    agent_type TEXT NOT NULL,
    session_id TEXT,
    cycle_id TEXT,
    started_at TEXT,
    ended_at TEXT,
    duration_ms INTEGER,
    status TEXT NOT NULL,
    prompt TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_agent_runs_started
    ON agent_runs(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_agent_runs_type_started
    ON agent_runs(agent_type, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_agent_runs_session_started
    ON agent_runs(session_id, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_agent_runs_created
    ON agent_runs(created_at DESC);

-- 2. Backfill from each domain table.
INSERT INTO agent_runs
    (id, agent_type, session_id, cycle_id, started_at, ended_at,
     duration_ms, status, prompt, created_at)
SELECT
    c.id, 'agent', c.session_id, c.id, c.started_at, c.ended_at,
    CASE WHEN c.ended_at IS NOT NULL
         THEN CAST((julianday(c.ended_at) - julianday(c.started_at)) * 86400000 AS INTEGER)
         ELSE NULL END,
    c.status, c.prompt, c.started_at
FROM cycles c;

INSERT INTO agent_runs
    (id, agent_type, session_id, cycle_id, started_at, ended_at,
     duration_ms, status, prompt, created_at)
SELECT
    wc.id, 'watcher', w.session_id, w.cycle_id, wc.timestamp, wc.timestamp,
    wc.duration_ms,
    CASE WHEN wc.triggered THEN 'triggered' ELSE 'ok' END,
    wc.prompt, wc.timestamp
FROM watcher_checks wc
JOIN watchers w ON w.id = wc.watcher_id;

INSERT INTO agent_runs
    (id, agent_type, session_id, cycle_id, started_at, ended_at,
     duration_ms, status, prompt, created_at)
SELECT
    d.id, 'dreamer', d.session_id, d.cycle_id, d.started_at, d.ended_at,
    d.duration_ms, d.status, d.prompt, d.started_at
FROM dreams d;

INSERT INTO agent_runs
    (id, agent_type, session_id, cycle_id, started_at, ended_at,
     duration_ms, status, prompt, created_at)
SELECT
    ds.id, 'dreamer_screen', ds.session_id, ds.cycle_id,
    ds.created_at, ds.created_at, ds.duration_ms,
    CASE WHEN ds.approved THEN 'approved' ELSE 'skipped' END,
    ds.prompt, ds.created_at
FROM dream_screens ds;

INSERT INTO agent_runs
    (id, agent_type, session_id, cycle_id, started_at, ended_at,
     duration_ms, status, prompt, created_at)
SELECT
    rmh.id, 'light_dreamer', rmh.session_id, rmh.cycle_id,
    rmh.created_at, rmh.created_at, rmh.duration_ms,
    'completed', rmh.prompt, rmh.created_at
FROM running_memory_history rmh;

INSERT INTO agent_runs
    (id, agent_type, session_id, cycle_id, started_at, ended_at,
     duration_ms, status, prompt, created_at)
SELECT
    o.id, 'ops_monitor', NULL, NULL, o.started_at, o.ended_at,
    o.duration_ms, o.status, o.prompt, o.created_at
FROM ops_runs o;

-- 3. Drop indexes that reference columns we're about to drop.
DROP INDEX IF EXISTS idx_cycles_started;
DROP INDEX IF EXISTS idx_cycles_session;
DROP INDEX IF EXISTS idx_dreams_session;
DROP INDEX IF EXISTS idx_dreams_session_status;
DROP INDEX IF EXISTS idx_ds_session;
DROP INDEX IF EXISTS idx_rmh_session;
DROP INDEX IF EXISTS idx_ops_runs_created;

-- 4. Drop duplicate columns from domain tables.
ALTER TABLE cycles DROP COLUMN session_id;
ALTER TABLE cycles DROP COLUMN started_at;
ALTER TABLE cycles DROP COLUMN ended_at;
ALTER TABLE cycles DROP COLUMN status;
ALTER TABLE cycles DROP COLUMN prompt;

ALTER TABLE dreams DROP COLUMN session_id;
ALTER TABLE dreams DROP COLUMN cycle_id;
ALTER TABLE dreams DROP COLUMN status;
ALTER TABLE dreams DROP COLUMN started_at;
ALTER TABLE dreams DROP COLUMN ended_at;
ALTER TABLE dreams DROP COLUMN duration_ms;
ALTER TABLE dreams DROP COLUMN prompt;

ALTER TABLE watcher_checks DROP COLUMN duration_ms;
ALTER TABLE watcher_checks DROP COLUMN timestamp;
ALTER TABLE watcher_checks DROP COLUMN prompt;

ALTER TABLE dream_screens DROP COLUMN session_id;
ALTER TABLE dream_screens DROP COLUMN cycle_id;
ALTER TABLE dream_screens DROP COLUMN duration_ms;
ALTER TABLE dream_screens DROP COLUMN created_at;
ALTER TABLE dream_screens DROP COLUMN prompt;

ALTER TABLE running_memory_history DROP COLUMN session_id;
ALTER TABLE running_memory_history DROP COLUMN cycle_id;
ALTER TABLE running_memory_history DROP COLUMN duration_ms;
ALTER TABLE running_memory_history DROP COLUMN created_at;
ALTER TABLE running_memory_history DROP COLUMN prompt;

ALTER TABLE ops_runs DROP COLUMN status;
ALTER TABLE ops_runs DROP COLUMN started_at;
ALTER TABLE ops_runs DROP COLUMN ended_at;
ALTER TABLE ops_runs DROP COLUMN duration_ms;
ALTER TABLE ops_runs DROP COLUMN prompt;
ALTER TABLE ops_runs DROP COLUMN created_at;

-- 5. Create views that rejoin each domain table with agent_runs so reader
-- code can access the familiar combined column set.  Readers use these
-- views; writers target the base tables + start/complete_agent_run.
CREATE VIEW cycles_full AS
SELECT c.id, c.backend, c.model, c.agent_role, c.strategy_name,
       c.config_snapshot, c.next_wake_at, c.structured_output,
       ar.session_id, ar.started_at, ar.ended_at, ar.status, ar.prompt
FROM cycles c JOIN agent_runs ar ON c.id = ar.id;

CREATE VIEW dreams_full AS
SELECT d.id, d.cycle_count_at_dream, d.assessment, d.learnings_json, d.error,
       d.delivered_at, d.delivered_cycle_id, d.reason,
       ar.session_id, ar.cycle_id, ar.status, ar.started_at, ar.ended_at,
       ar.duration_ms, ar.prompt
FROM dreams d JOIN agent_runs ar ON d.id = ar.id;

CREATE VIEW watcher_checks_full AS
SELECT wc.id, wc.watcher_id, wc.check_number, wc.triggered, wc.summary,
       wc.reason, wc.error,
       ar.duration_ms, ar.started_at AS timestamp, ar.prompt
FROM watcher_checks wc JOIN agent_runs ar ON wc.id = ar.id;

CREATE VIEW dream_screens_full AS
SELECT ds.id, ds.approved, ds.reason,
       ar.session_id, ar.cycle_id, ar.duration_ms,
       ar.started_at AS created_at, ar.prompt
FROM dream_screens ds JOIN agent_runs ar ON ds.id = ar.id;

CREATE VIEW running_memory_history_full AS
SELECT rmh.id, rmh.cycle_number, rmh.content,
       ar.session_id, ar.cycle_id, ar.duration_ms,
       ar.started_at AS created_at, ar.prompt
FROM running_memory_history rmh JOIN agent_runs ar ON rmh.id = ar.id;

CREATE VIEW ops_runs_full AS
SELECT o.id, o.assessment, o.error,
       ar.status, ar.started_at, ar.ended_at, ar.duration_ms,
       ar.prompt, ar.created_at
FROM ops_runs o JOIN agent_runs ar ON o.id = ar.id;
""",
)
