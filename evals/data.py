"""Where eval data lives on the operator's machine: prod DB copies, never in git."""

from printer.support.paths import PRINTER_DIR

EVALS_DIR = PRINTER_DIR / "evals"
PROD_DB = EVALS_DIR / "prod.db"
SCENARIOS_DIR = EVALS_DIR / "scenarios"
WORKTREES_DIR = EVALS_DIR / "worktrees"
EXPERIMENTS_DIR = EVALS_DIR / "experiments"
