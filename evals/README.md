# Evaluating agent changes

Prompt and agent changes can't be truly backtested: research tools hit the live web, and markets never replay. Instead, the harness in `evals/` compares a change against the current code on situations frozen from a running instance's history, and measures what the agent decides, never P&L. It is dev-only: it never runs in the instance and never ships in the image. It reads a copy of the instance's database at `~/.printer/evals/prod.db`, at this checkout's schema, and never writes it.

```bash
# Freeze past runs of a role as scenarios: the session as it stood, its strategies, its prompt
uv run s eval capture --suite dreamer_screen --since 2026-09-20 --until 2026-09-28

# Run them on the current code and on a candidate (uncommitted changes included), then compare
uv run s eval run --suite dreamer_screen --arm head=HEAD --arm candidate=worktree \
  --model custom_openai:gpt-6-luna:low
uv run s eval show
```

**On your own instance.** Run Printer at the same commit as the checkout you'll use for evals. Capture skips a run that didn't record the commit it ran on, and needs that commit in your clone. Commit your strategy files before you start Printer. Capture uses git to read strategies from the recorded commit instead of your working tree, so a run with an uncommitted strategy file passes capture but fails every trial. Printer gets the commit from the `BUILD_SHA` environment variable. Neither `uv run printer start` nor `uv run s docker start` sets it. Once you have runs to evaluate, copy your instance's database to `~/.printer/evals/prod.db`. The harness refuses copies with an older schema.

- **From source**, start Printer with `BUILD_SHA=$(git rev-parse HEAD) uv run printer start`. To copy the database, run `uv run printer backup-db --out ~/.printer/evals/prod.db`.
- **In Docker**, run `docker compose build --build-arg BUILD_SHA=$(git rev-parse HEAD)`, then `docker compose up -d`. To copy the database, run `docker compose exec -T -u printer printer printer backup-db --out /home/printer/.printer/evals.db`, then `mkdir -p ~/.printer/evals` and `docker compose cp printer:/home/printer/.printer/evals.db ~/.printer/evals/prod.db`.

Trials and judge calls spend real model usage and sign in as the product does. Each trial runs an agent from source on that machine, so the `.env.prod` there should hold only the model credential. Run `ctl --prod` from another machine ([Running on a server](../docs/operations.md#running-on-a-server)).

- **Claude:** runs use the `ANTHROPIC_API_KEY` in the checkout's `.env.prod` when it is set, and its `CLAUDE_CODE_OAUTH_TOKEN` otherwise.
- **`custom_openai`:** follows `CUSTOM_OPENAI__AUTH_MODE` in the environment or `.env`. By default it uses this machine's own ChatGPT sign-in (`uv run printer setup` → Continue with ChatGPT). The eval's own process renews it and gives each trial an hour-long access token, never the sign-in itself, so a review still running when its token lapses ends there. With `api_key`, trials use the key and its endpoint. Either way, trials get custom_openai's other settings that are set (context window, web search, model, effort), as the product reads them.
- **Limits:** a trial that meets the plan's usage limit stops the run before the next trial starts, as does a lost sign-in, or a lapsed token the token endpoint won't renew. On the plan, eval usage counts toward its limits. If your instance runs on the same plan, a capped plan pauses its GPT sessions too.

**Reading a result.** Each arm rebuilds the role's inputs with its own code and runs the role on a real model. For each arm, `eval show` counts the trials that reproduced the instance's stored prompt byte for byte. With `--diffs`, it prints the first line where a trial's prompt differs. The comparison between arms counts every trial that reached a decision, even if its prompt differed. Only the comparison with the instance's own decisions requires both an exact prompt match and the same model the instance ran. `eval show` compares the arms' yes/no decisions on the same scenarios with an exact paired test; for a role that writes text, `uv run s eval judge --arms head,candidate` has a model compare the two outputs by the role's rubric in `evals/rubrics/`, blind to which arm wrote which and asked in both orders.

**What the harness replays.** The supporting roles (dream screen, deep dream, light dream, optimizer) replay today; the main agent doesn't. A replay reads the session's database as it stood, not its workspace files or outside pages, and on a Claude harness the CLI still tells the role today's date.

The `summarize` suite replays fetch_webpage's summarizer on the instance's queries to PDFs: capture fetches each PDF again, and every arm reads that one file with its own PDF code, so a change to PDF reading is compared too. The instance stores no summarizer prompt, so no arm matches it.

**What it doesn't tell you.** Each arm runs each scenario once, so a small difference is a direction, not a result. A p-value that isn't significant doesn't mean the arms are equal. The review judge sees the evidence each review cites but not the history the review covered, so it scores how checkable a review looks, not whether it's true.

Everything the agents see (each strategy's system prompt, tool descriptions and schemas, subagent and role prompts, cycle prompts) is pinned by golden snapshot suites in `tests/golden/`, for shared prompts and the bundled strategies. A prompt change shows up as a reviewable diff.
