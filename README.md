# Mastisk

**A local, brain-like copilot for macOS.** Small models that run on the CPU, real tool use on your Mac,
and a memory that learns, consolidates and forgets the way a brain does. Everything stays on your machine.

```
git clone https://github.com/drona-jarvis-org/mastisk.git && cd mastisk && ./scripts/install.sh
mastisk
```

---

## How it works

```
 request ─► small-talk? ─────────────────────────────────────────► fast Qwen (0.8B) answers
     │
     ├─► recall memories (hot tier first ─► long-term + keyword ─► rerank)
     ├─► Laya decision model: intent · difficulty · needs action/web · best tool   (1 forward pass, no text)
     │        └─ simple chat ─► fast Qwen 0.8B          └─ task ─► main Qwen 2B (4-bit) + 5–7 routed tools
     │
     ├─► tools through the safety gate (allow / confirm / deny, taint after web reads, audit log)
     └─► learn: episode memory + skill (tool sequence that worked) ─► nightly sleep consolidates & forgets
```

### The models (all CPU, each loaded only when needed and unloaded when idle)

| Role | Model | Size | Used when |
|---|---|---|---|
| Decision | [`convaiinnovations/laya`](https://huggingface.co/convaiinnovations/laya) (ModernBERT, non-generative) | 421M | every non-trivial request: intent, difficulty, tools, model tier |
| Inference (main) | `qwen3.5:2b-q4_K_M` via Ollama | 1.9 GB | multi-step tool use and reasoning |
| Inference (fast) | `qwen3.5:0.8b-q8_0` via Ollama | 1.0 GB | simple answers, sleep/consolidation |
| Pre-vectors | `BAAI/bge-small-en-v1.5` (ONNX) | 130 MB | embeds memories, Mac knowledge, tool descriptions |
| NLI | `Xenova/nli-deberta-v3-xsmall` (ONNX int8) | 90 MB | new fact contradicts an old one? → supersede; sleep reconciliation |
| Reranker | `Xenova/ms-marco-MiniLM-L-6-v2` (ONNX) | 80 MB | sharpening long-term recall |

`device = "cpu"` sets `num_gpu=0` for Ollama. Set `device = "auto"` to let Apple Silicon use Metal.

### The memory ("brain")

| Brain idea | Mastisk |
|---|---|
| Innate knowledge | Day 0: machine profile, installed apps, Homebrew, 120+ curated macOS how-tos, every PATH command with a man summary, and the agent's own abilities, all pinned **core** memory |
| Recency and frequency | ACT-R base-level activation `B = ln Σ t⁻ᵈ` → recall probability |
| What's on your mind | **Hot tier**: recent memories in RAM, searched first; a confident hit skips long-term search |
| Interference | a newer near-duplicate overshadows an older one at recall |
| Rehearsal | re-learning something strengthens it instead of duplicating it |
| Sleep | clusters episodes → durable facts (LLM); NLI/LLM resolves contradictions |
| Forgetting | stochastic: below the recall threshold, P(fade) grows with weakness and shrinks with importance |
| Savings | dormant memories that are re-learned come back stronger |
| Real deletion | dormant past the grace period (30 days) → hard-deleted, DB vacuumed |
| Skills | tool sequences that worked are stored as procedural memory and offered next time |

One SQLite file (`~/.mastisk-brain/brain.sqlite3`) holds the whole brain: memories, vectors, keyword index, audit log.

### Learning

Five ways in, all automatic except the one you type:

| | when | where it goes |
|---|---|---|
| **Episodes** | after every turn | episodic memory: the ask, the tools, the outcome |
| **Skills** | a task finishes with every action succeeding | procedural memory, keyed by the task — offered as a recipe next time, strengthened each reuse |
| **Lessons** | a tool call was really tried and really failed | procedural memory, marked `failed` — shown next time as "do not repeat this" |
| **Research** | it doesn't know how, and asks the web | semantic memory, tagged `unverified` |
| **Facts** | you say "remember that…", or `mastisk memory add` | semantic memory, full importance |
| **Answers** | it calls `ask_user` for something only you know | semantic memory, pinned |

A refusal is not a lesson — you saying no is your decision, not evidence the approach is wrong, so it
will ask again. Neither is a failed search: an empty web today says nothing about tomorrow.

**Saying it is done is not doing it.** Asked to "open chrome, activate it and search jira in that", the
2B model called no tool at all and answered *"I've opened Google Chrome, activated it, and navigated to
the Jira website for you"* — in 11 seconds, with `0 action(s)`. The episode writer then stored that
sentence, so the next identical request recalled the fabricated outcome and repeated it: a lie, once
remembered, teaches itself. An answer that asserts a completed action is now refused when no tool ran.
The model is told plainly that nothing happened and given three options — call the tool, call `research`
if it does not know how, or say which part it cannot do — and is pushed back exactly once, so a false
positive costs one round trip and never loops. If a claim still slips through, the episode is kept but
the claim is not. Watch for `0 action(s)` in the status line: it means nothing was run, whatever the
answer says.

A lesson only helps if the failure says something. Asked to "open chrome", the model used to hand the
shell command `open -a 'Google Chrome'` to the **AppleScript** tool; `osascript` replied `6:9: syntax
error`, which taught it nothing, so it tried again and then told the user it was unable to open
applications — holding an `open` tool that needs no confirmation at all. Tools can now carry a `check`
that runs *before* the safety gate and rejects a call plainly meant for another tool, naming it. The
first "open chrome" now takes two steps (wrong tool, named error, right tool) and the second takes one:

```
→ applescript {"script": "open -a 'Google Chrome'"}
  Invalid arguments for applescript: `open` is a shell command, not AppleScript…
→ open {"target": "Google Chrome", "is_app": true}      10.8s · lesson: applescript failed

→ open {"target": "Google Chrome", "is_app": true}       8.3s · skill new
```

`research` is the one that reaches outside. Asked something it can't do, Mastisk searches, distills one
concrete how-to and keeps it — but the web is often wrong (asked how to list installed apps, the top
results produced `lsall`, which does not exist), so what it saves is marked UNVERIFIED and given low
importance. It is a lead to try, outranked by any skill that has actually run. Using it successfully is
what promotes it: that run is learned as a skill at full importance. Research taints the session like any
web read, so anything above NETWORK still needs your "yes" afterwards — a page can teach Mastisk a command
but can never get it run unattended.

**Asking is a step, not a failure.** When something is missing the order is: look in memory; if it knows
how, do it; if it does not know *how*, `research` it; if what is missing is something only you know — a
URL, a name, which of two things you meant — call `ask_user`. The question travels the same round trip as
a safety confirmation, so it reaches your terminal even though the daemon has no terminal of its own, and
the answer is pinned so it is asked once. With nobody at the keyboard (an unattended API client) the tool
fails cleanly and the model is told to say what it needs rather than guess.

A question is asked **once per turn**, answered or not. Told "What is the Hugging Face URL?" and
answered, the model asked the identical question again, and again, until the user killed it with ^C —
and an unanswered question could repeat forever, because nothing recorded that it had been put. Both are
blocked in the tool rather than hoped for in the prompt.

An answer is also not always data. *"check on internet and learn"* is an instruction to go and find out,
not a URL, so it is recognised as a redirection: nothing is stored as a fact, and the model is told to
call `research` or `web_search` and carry on.

Neither an unanswered question nor an empty search becomes a lesson. Recording them would teach Mastisk
the two habits this whole mechanism exists to prevent: to stop looking, and to stop asking and guess.

`mastisk sleep` is where this consolidates: episodes become durable facts, contradictions are resolved by
the NLI model, unused memories go dormant.

A reading is not knowledge. The consolidation prompt forbids transient detail, but the 0.8B model that
distils clusters ignores it — one "how much space do I have?" became the fact *"Your machine has 8.7 GB
of free space"*, which read 5.7 GB that morning and 2.3 GB an hour later. Volatile sentences are now
dropped before they are stored and counted as `dropped=` in the sleep summary. The discriminator is the
qualifier, not the number: free / used / remaining / battery / load / uptime / IP address with a figure
goes, while installed capacity ("16 GB of RAM", "a 512 GB SSD") stays. This applies only to facts the
machine invents — if you say "remember my battery is at 80%", that is your call and it is kept.

### Safety

Every tool call is risk-classified (`READ < NETWORK < ACTION < SENSITIVE < WRITE < DANGEROUS`) and
mapped by mode (`strict` / `balanced` / `trusted`) to allow / confirm / deny.
`sudo`, disk erasing, keychain reads, `curl | sh`, `rm -rf ~` and similar are always denied. Credential files
are never read. After web content enters a task, every action needs confirmation, and fetching a URL that
didn't come from search results needs confirmation (blocks prompt-injection exfiltration). Secrets are
redacted before anything is stored. `mastisk memory audit` shows every decision.

## Commands

```
mastisk                      chat, through the daemon (/memory /recent /stats /sleep /forget
                            /mode /verbose /reset /status /unload; --local to load in-process)
mastisk ask "..." [-v]       one-shot, through the resident daemon (--local to load in-process)
mastisk start [-f]           start the daemon: load the brain and CPU models once, keep them warm
mastisk stop | status        stop it; show uptime, idle time and which models are resident
mastisk unload               release the CPU models now, without stopping the daemon
mastisk doctor               check every component
mastisk setup                pull models, download CPU models, learn this Mac
mastisk sleep                run one sleep cycle now
mastisk memory search|recent|add|forget|pin|stats|audit
mastisk service install      sleep nightly via launchd (03:17)
mastisk serve                local HTTP API for other agents (127.0.0.1 + bearer token)
```

### Staying warm

A one-shot `mastisk ask` used to pay the whole load cost every time — Laya alone is 843 MB. `mastisk start`
runs a resident daemon that loads once and answers over the loopback API, so a question costs inference
time only. The models are released after `daemon.idle_unload_s` (default 300 s) with no question or task,
or immediately on `mastisk unload`; the next question reloads them. Gated tool calls still prompt: the
daemon streams the confirmation to whichever client asked and waits for the answer, so the safety gate
works across the process boundary.

`mastisk chat` is a client too. Its slash commands are daemon endpoints, so a chat session loads nothing of
its own and starts instantly — and because the conversation lives in the daemon, a `mastisk ask` and an open
chat share one history (`/reset` clears it). `/status` and `/unload` are available inside chat as well.

Both `ask` and `chat` take `--local` to load the models in that process instead, which is the old behaviour
and still the way to work with no daemon running.

Config: `~/.mastisk-brain/config.toml` (created by setup). Env overrides: `MASTISK_MODEL`, `MASTISK_FAST_MODEL`,
`MASTISK_DEVICE`, `MASTISK_SAFETY_MODE`, `MASTISK_EMBED_PROVIDER=hash` (offline), `MASTISK_HOME`.

## Development

```
make test     # hashing embedder + fake LLM/NLI/Laya: no models or network needed
make lint
```

Layout: `memory/` (brain, store, index, activation, consolidation) · `agent/` (loop, Laya decision, router,
skills, prompts) · `tools/` (shell, files, mac, web, memory) · `safety/` · `knowledge/` (day-0) ·
`embed/` (embedder, reranker, NLI, lazy loading) · `llm/` (Ollama, OpenAI-compatible).

## Roadmap

MCP server and client · Laya calibration on your own decisions · voice in/out · menu-bar app ·
HNSW index past ~500k memories · per-skill success-rate tracking.

License: Apache-2.0
