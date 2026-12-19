# Contributing to Printer

Issues and pull requests are welcome. I maintain Printer on my own, so replies may take a while. For anything bigger than a small fix, open an issue first so we can agree on the approach.

## What to keep private

Report security problems privately as described in [SECURITY.md](SECURITY.md). Don't open a public issue.

Never paste API keys or tokens, the contents of `.env` or `.env.prod`, or logs or screenshots that show positions, orders or balances. Remove those details from anything you paste.

## Reporting a bug

- Include the commit from `git rev-parse HEAD`.
- Say whether you ran Printer from source or in Docker, on macOS or Linux, and which harness you used.
- Describe what you did, what you expected and what happened.
- Include the relevant lines from `~/.printer/logs/printer.log` or `docker compose logs printer` with secrets and positions removed.

## Pull requests

Keep each pull request to one change. Add tests for what you change and run `uv run s check` before opening the pull request. [AGENTS.md](AGENTS.md) has the code conventions.

Changes to anything agents see, including prompts and tool descriptions, show up as a diff in the golden snapshots under `tests/golden/`. When a golden is stale, use the command in the failing test's message to regenerate the snapshots for that test file and include the diff. `uv run pytest --update-goldens` runs the whole test suite.
