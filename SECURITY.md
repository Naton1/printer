# Security

[docs/architecture.md](docs/architecture.md) explains how Printer enforces the protections below.

## Reporting a vulnerability

Report vulnerabilities privately through [GitHub's advisory form](../../security/advisories/new) (the **Security** tab, then **Report a vulnerability**). Don't open a public issue. Include the commit you tested, how Printer was running (container or source, which harness), steps to reproduce, and which security boundary the vulnerability crosses. Test on your own instance with paper-trading keys.

I'm the only maintainer and handle reports on a best-effort basis, but you'll get a reply. There's no bug bounty. Printer has no releases yet, so there's no supported-versions list, and fixes land on `main`.

**In scope:** a way around anything under [What Printer enforces](#what-printer-enforces), such as an order reaching the broker without passing the risk manager.

**Not vulnerabilities:** prompt injection that steers an agent within its limits, bad trades included; anything under [Known limits](#known-limits); anything that starts from operator access; flaws in a broker, model provider or agent CLI.

## Threat model

Printer protects the money in the broker account, broker credentials, the dashboard password and stored model logins, and the database and position ledger.

- **Trusted: the operator and host.** Anyone with access to the host, `.env` or the dashboard password controls trading. Strategy files are trusted too, since a scripted one runs Python inside the server.
- **Untrusted: LLM agents.** Anything an agent reads (web pages, documents, news, social posts) can steer it. Its saved notes and files carry that influence into later cycles. Printer doesn't try to detect injected instructions. Instead, it limits what a steered agent can do. Text an agent reads, and text it saved earlier, can also imitate Printer's own prompt sections, operator messages and platform notices included, so a steered agent can leave itself a note that later reads as an instruction from you. This changes what an agent believes, not what it can do.

## What Printer enforces

- **[Risk manager](docs/architecture.md#risk-management).** The server checks every agent order before it reaches the broker. Orders that only reduce a position skip the limits on new risk, so a tripped circuit breaker never blocks an exit. An account-level backstop can limit risk across all sessions combined. A restricted-symbol list blocks both buys and sells of each symbol on it, and no strategy can override it.
- **Scoped tools.** The server maps each run's tool token to one session, its markets and its limits. The token expires when the run ends. A session's main agent gets order tools. In a scripted strategy, any agent the script starts with `run_agent` gets all the script's tools, including order tools, unless the script passes a narrower list. That agent runs in the same session, so its orders go through the same risk checks. All other agents, including subagents, watchers and dream agents, get no order tools. A helper agent with a shell can still read its parent's tool token (see [Known limits](#known-limits)).
- **[Virtual book](docs/architecture.md#position-isolation).** Sessions share a broker account but keep separate ledgers. A session's tools act only on its own positions and orders. Reconciliation alerts you when the ledgers drift from the broker's records.
- **Document worker.** A separate process outside the server parses PDFs, Office files, images and fetched web pages. It gets no credentials.
- **ChatGPT sign-in.** The `custom_openai` login stays in the server process, where its loop and tools run. The login record (`~/.printer/auth/openai.json`) doesn't appear in any agent's sandbox row. The record renews itself. You can revoke it with `printer openai-auth sign-out` or `printer setup` → Sign out.
- **[Container sandbox](docs/architecture.md#docker-deployments-workspaces-and-sandbox).** In Docker, agents get a shell to run commands and file tools to write files. A kernel sandbox confines the agents, the document worker and the headless browser. They refuse to start without it. A session's agents can reach that session's files, but not the database, logs, stored credentials, backups or other sessions' files. No process has a broker key, the dashboard password or the API token in its environment. Each agent gets only the model login it uses.
- **Dashboard.** Access is by password, with rate-limited login and a check against cross-site requests. The Docker setup that ships with Printer exposes the dashboard only on the host's loopback interface.

## Known limits

- **Limits are opt-in.** Printer skips any limit you don't set, including the account-level backstop. A capital allocation alone still caps what a strategy can commit, with each option position counted at its max loss ([details](docs/architecture.md#risk-management)). In live mode, Printer refuses to run a strategy without one. In paper mode, if you set nothing, the broker account is the only ceiling.
- **A steered agent can still trade badly within its limits.** Limits bound the damage by gating new orders, and they never close a position for you.
- **Outside Docker nothing is confined.** Agents run as your user. The Claude and `custom_openai` runtimes limit an agent's file reads to Printer's source and its working folder. The ops monitor can also read the logs. Each runtime checks those reads itself, and the kernel doesn't enforce the limit. A `codex` agent's shell can read any file you can. Assume any agent can read any file you can, including `.env`, and keep live keys in the container. If you turn on shell access for an agent, assume it can run anything you can.
- **The CLI's credential is stored in `.env`.** With `PRINTER_API_TOKEN` set, that token is what `printer ctl` and scripts send, and the stored password hash only checks logins. Without a token, the hash is the credential. Anyone who can read the credential can use the dashboard as you. Logging out doesn't revoke a login on the server, and the server never expires one. A browser's login stays valid until the password or the token changes. To revoke access, change the password, and the token if one is set, then restart Printer.
- **Without a password, any local process controls the dashboard.** Printer allows passwordless access only on localhost. In that case, the dashboard answers only requests addressed to localhost and accepts changes from a browser only if they come from the dashboard's own pages. Set a password for anything beyond solo local use. Docker requires one.
- **Agents can reach the dashboard login.** A steered agent in the container can try passwords. Rate limiting slows down guessing, but there's no lockout. The agent can also try API tokens. Printer doesn't rate-limit those attempts, so it won't start with a token shorter than 32 characters. Keep the random one setup writes.
- **A confined agent can still do damage.** It can stop or slow the server and other agents, or make the database unreadable until you restore its permissions ([full list](docs/architecture.md#docker-deployments-workspaces-and-sandbox)). A process an agent starts detached from its run can keep running until the container restarts, even after the run ends and you stop the session. It stays inside that session's sandbox. A `codex` agent can also replace the stored Codex login because Printer writes each run's refreshed login back. To restore it, sign Codex in again, re-run setup and restart Printer.
- **Egress is open.** An agent can send its own run's credentials anywhere: its tool token and, if its runtime holds one, its model login, which outlives the run. A Claude agent holds its Claude subscription token, or your Anthropic API key when you set one. From source with neither, it uses your own Claude Code login. A `codex` agent holds a copy of the Codex login. On a ChatGPT sign-in, that's a login to the account, not only to the model. Printer starts Codex with the account's apps, plugins and image generation switched off. That keeps them out of the agent's tool list. The agent can still use the login without Printer. The fetch tools aren't a network boundary, so assume an agent can reach whatever the host can.
- **A session's agents are one trust domain.** On every harness that gives agents a shell, a helper agent can read its parent's tool token because they share the session's workspace. The ops monitor reads every session's data, so what any agent writes can steer it.
- **Links in alerts.** Agent feedback (its first 500 characters) and ops-monitor findings reach your alert webhook as the agent wrote them, links included. A steered agent can put any link in one of these alerts.

## Operator checklist

- Run in Docker, and check that the startup log reports the agent sandbox as confined.
- Start on paper. Go live with `TRADING_MODE=live` and live keys on a fresh database ([how](docs/operations.md#going-live)). Paper sessions and positions don't carry over, and Printer refuses to start on a database that belongs to the other mode.
- Fund the broker account with only what Printer may lose, and turn off margin, short selling or options its strategies don't need.
- Give every strategy a capital allocation and explicit limits, and review its allowed symbols.
- Take the password `printer setup` generates, or set another long random one, even on localhost. Agents can reach the login.
- Access the dashboard (plain HTTP) over an SSH tunnel or a private network. Never expose its port to the internet.
- Keep `.env` readable by its owner only. It holds the broker keys, the password hash and the API token. It can also hold the Claude subscription token, an API key and a copy of the Codex sign-in.
- Keep live credentials (another instance's `.env`, keys to your server) off any machine where agents run outside Docker.
- Run one-off container commands with `exec -T` ([why](docs/operations.md#docker)).
- Configure an alert webhook, and review the ops monitor's findings.
