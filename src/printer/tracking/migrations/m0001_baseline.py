"""Baseline schema — complete database schema."""

from printer.tracking.migrations import Migration

migration = Migration(
    version=1,
    description="Baseline schema",
    sql="""\
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    strategy_name TEXT NOT NULL,
    backend TEXT NOT NULL,
    model TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    status TEXT NOT NULL DEFAULT 'running',
    cycle_count INTEGER DEFAULT 0,
    next_wake_at TEXT,
    broker TEXT NOT NULL DEFAULT 'alpaca'
);

CREATE INDEX IF NOT EXISTS idx_sessions_strategy ON sessions(strategy_name);
CREATE INDEX IF NOT EXISTS idx_sessions_started ON sessions(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_status ON sessions(status);

CREATE TABLE IF NOT EXISTS cycles (
    id TEXT PRIMARY KEY,
    session_id TEXT DEFAULT '',
    backend TEXT NOT NULL,
    model TEXT NOT NULL,
    agent_role TEXT NOT NULL,
    strategy_name TEXT DEFAULT '',
    config_snapshot TEXT DEFAULT '{}',
    started_at TEXT NOT NULL,
    ended_at TEXT,
    status TEXT NOT NULL DEFAULT 'running',
    output TEXT DEFAULT '',
    prompt TEXT DEFAULT '',
    next_wake_at TEXT,
    structured_output TEXT
);

CREATE INDEX IF NOT EXISTS idx_cycles_strategy ON cycles(strategy_name);
CREATE INDEX IF NOT EXISTS idx_cycles_started ON cycles(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_cycles_session ON cycles(session_id);

CREATE TABLE IF NOT EXISTS order_logs (
    id TEXT PRIMARY KEY,
    cycle_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    qty TEXT NOT NULL,
    order_type TEXT NOT NULL,
    limit_price TEXT,
    fill_price TEXT,
    cost_basis TEXT,
    status TEXT DEFAULT 'submitted',
    order_id TEXT,
    fee TEXT,
    FOREIGN KEY (cycle_id) REFERENCES cycles(id)
);

CREATE INDEX IF NOT EXISTS idx_order_logs_cycle_id ON order_logs(cycle_id);
CREATE INDEX IF NOT EXISTS idx_order_logs_timestamp ON order_logs(timestamp);

CREATE TABLE IF NOT EXISTS tool_calls (
    id TEXT PRIMARY KEY,
    cycle_id TEXT,
    timestamp TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    args_json TEXT NOT NULL DEFAULT '{}',
    duration_ms INTEGER NOT NULL,
    error TEXT,
    result_text TEXT,
    FOREIGN KEY (cycle_id) REFERENCES cycles(id)
);

CREATE INDEX IF NOT EXISTS idx_tool_calls_cycle_id ON tool_calls(cycle_id);

CREATE TABLE IF NOT EXISTS cycle_output (
    cycle_id TEXT NOT NULL,
    line_num INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (cycle_id, line_num),
    FOREIGN KEY (cycle_id) REFERENCES cycles(id)
);

CREATE TABLE IF NOT EXISTS portfolio_snapshots (
    id TEXT PRIMARY KEY,
    cycle_id TEXT,
    session_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    equity TEXT NOT NULL,
    cash TEXT NOT NULL,
    daily_pnl TEXT NOT NULL,
    FOREIGN KEY (cycle_id) REFERENCES cycles(id)
);

CREATE INDEX IF NOT EXISTS idx_portfolio_snapshots_cycle_id ON portfolio_snapshots(cycle_id);
CREATE INDEX IF NOT EXISTS idx_portfolio_snapshots_session ON portfolio_snapshots(session_id);

CREATE TABLE IF NOT EXISTS agent_memory (
    session_id TEXT NOT NULL,
    key TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (session_id, key)
);

CREATE TABLE IF NOT EXISTS watchers (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    cycle_id TEXT NOT NULL,
    prompt TEXT NOT NULL,
    symbols_json TEXT NOT NULL,
    poll_seconds INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL,
    triggered_at TEXT,
    trigger_details TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_watchers_session ON watchers(session_id);
CREATE INDEX IF NOT EXISTS idx_watchers_status ON watchers(status);

CREATE TABLE IF NOT EXISTS watcher_checks (
    id TEXT PRIMARY KEY,
    watcher_id TEXT NOT NULL,
    check_number INTEGER NOT NULL,
    triggered INTEGER NOT NULL DEFAULT 0,
    summary TEXT NOT NULL DEFAULT '',
    output TEXT NOT NULL DEFAULT '',
    duration_ms INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    FOREIGN KEY (watcher_id) REFERENCES watchers(id)
);
CREATE INDEX IF NOT EXISTS idx_watcher_checks_watcher ON watcher_checks(watcher_id);

CREATE TABLE IF NOT EXISTS session_positions (
    session_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    qty TEXT NOT NULL DEFAULT '0',
    avg_entry_price TEXT NOT NULL DEFAULT '0',
    realized_pnl TEXT NOT NULL DEFAULT '0',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (session_id, symbol)
);

CREATE TABLE IF NOT EXISTS session_order_map (
    order_id TEXT PRIMARY KEY,
    client_order_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    qty TEXT NOT NULL,
    filled_qty TEXT NOT NULL DEFAULT '0',
    filled_avg_price TEXT,
    status TEXT NOT NULL DEFAULT 'submitted',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    total_fees TEXT NOT NULL DEFAULT '0'
);

CREATE INDEX IF NOT EXISTS idx_session_order_map_session
    ON session_order_map (session_id);
""",
)
