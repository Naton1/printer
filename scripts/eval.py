"""Compare agent changes on situations frozen from prod (see evals/).

Usage:
    uv run s eval capture --suite ROLE --since DATE --until DATE [--per-session N] [--limit N]
    uv run s eval scenarios [--suite ROLE]
    uv run s eval run --suite ROLE --arm NAME=SOURCE [--arm ...] [--own-mandate NAME]
        [--model HARNESS:MODEL:EFFORT] [--arm-model NAME=HARNESS:MODEL:EFFORT] [--scenario ID ...]
        [--concurrency N] [--seed N]
    uv run s eval show [EXPERIMENT] [--diffs]
    uv run s eval judge [EXPERIMENT] --arms FIRST,SECOND [--model HARNESS:MODEL:EFFORT]
        [--concurrency N] [--timeout SECONDS]

Copy a prod database to ~/.printer/evals/prod.db first, at this code's schema;
evals only read it. A ROLE is one a trial can run (optimizer,
dreamer_screen, dreamer, light_dreamer, summarize). A SOURCE is ``worktree`` (the working tree,
uncommitted files included) or any commit-ish; each runs in its own environment,
synced from its commit's uv.lock. Model trials use .env.prod's Anthropic API key or
Claude sign-in (claude_agent_sdk), or custom_openai's login as CUSTOM_OPENAI__AUTH_MODE
selects it: this machine's ChatGPT sign-in by default (see evals/README.md). A judge
compares two arms' outputs by the role's rubric in evals/rubrics/.
"""

from evals.cli import app

if __name__ == "__main__":
    app()
