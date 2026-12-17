"""Command-line interface.

    mastisk                 interactive chat (default; uses the daemon, --local to load here)
    mastisk ask "..."       one-shot request
    mastisk setup           first-run: config, pull models, download CPU models, day-0 bootstrap
    mastisk doctor          health check of every component
    mastisk sleep           run one sleep cycle (consolidate, reconcile, forget, purge)
    mastisk memory ...      inspect and edit memory
    mastisk service ...     nightly sleep via launchd
    mastisk serve           local HTTP API for other agents
    mastisk start/stop      resident daemon: load the models once, keep them warm
    mastisk status          daemon uptime, idle time and which models are resident
    mastisk unload          release the CPU models now, without stopping the daemon
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from typing import Any

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn
from rich.prompt import Confirm
from rich.table import Table

from mastisk import __version__
from mastisk.config import load_config, write_default_config
from mastisk.safety import Verdict

app = typer.Typer(add_completion=False, no_args_is_help=False, help="Mastisk — a local, brain-like Mac copilot.")
memory_app = typer.Typer(help="Inspect and edit memory.")
service_app = typer.Typer(help="Nightly sleep cycle via launchd.")
app.add_typer(memory_app, name="memory")
app.add_typer(service_app, name="service")
console = Console()


# ------------------------------------------------------------------------------------------ helpers
def _confirm(tool: str, description: str, verdict: Verdict) -> bool:
    risk = verdict.risk.name if verdict.risk is not None else "DENY"
    console.print(Panel(f"[bold]{description}[/bold]\n[dim]{tool} · risk {risk} · {verdict.reason}[/dim]",
                        title="Mastisk wants to act", border_style="yellow"))
    try:
        return Confirm.ask("Allow?", default=False)
    except (EOFError, KeyboardInterrupt):
        return False


def _ask_user(question: str, reason: str = "") -> str:
    """Mastisk needs something only you know. Blocks the turn until you type it (empty = don't know)."""
    console.print(Panel(f"[bold]{question}[/bold]" + (f"\n[dim]{reason}[/dim]" if reason else ""),
                        title="Mastisk needs to know", border_style="cyan"))
    try:
        return console.input("[bold cyan]your answer ›[/] ").strip()
    except (EOFError, KeyboardInterrupt):
        return ""


def _auto_yes(tool: str, description: str, verdict: Verdict) -> bool:
    console.print(f"[yellow]auto-approved[/yellow] {description}")
    return True


# A shell command or an AppleScript is the one piece of a turn the user most needs to read in full:
# it is the thing that actually ran on their machine. Truncating it to 120 characters, as this did,
# cut the end off every pipeline — and the end of a pipeline is where the damage would be.
def _call_text(name: str, args: dict[str, Any], *, full: bool) -> str:
    if name == "shell":
        return str(args.get("command", ""))
    if name == "applescript":
        script = str(args.get("script", ""))
        return script if full else " ".join(script.split())[:200]
    rendered = json.dumps(args, ensure_ascii=False)
    return rendered if full else rendered[:200]


def _event_printer(verbose: bool):
    """What the user sees while a turn runs.

    Quiet by default — tool calls and the two pushbacks, because those are things happening *to*
    their machine or on their behalf and should never be silent. Everything else is verbose, where
    the point is to be able to answer "why did it do that" afterwards without reading the log.
    """
    def on_event(kind: str, data: dict[str, Any]) -> None:
        if kind == "decide" and verbose:
            sig = data.get("signals") or {}
            console.print(f"[dim]decide: {data['source']} intent={data['intent']} {data['complexity']}"
                          f"{' fast-model' if data['fast'] else ''} {sig} tools={data['tools']}[/dim]")
        elif kind == "recall" and verbose:
            console.print(f"[dim]recall: {data['count']} memories from {data['tier']} tier in {data['ms']:.0f} ms,"
                          f" {data['skills']} skill hint(s)[/dim]")
        elif kind == "thinking" and verbose:
            console.print(Panel(data.get("text", "").strip() or "(nothing)", title="thinking",
                                border_style="magenta", title_align="left"))
        elif kind == "corrected":
            how = data.get("how", "")
            conf = data.get("confidence", 0.0)
            # Which detector fired is worth a word: a wrongly retracted turn is the one event the
            # user needs to be able to attribute, and "laya 0.52" says far more than "corrected".
            seen = f" ({how} {conf:.2f})" if how == "laya" else f" ({how})" if how else ""
            console.print(f"[yellow]! you said that was wrong{seen} — retracted "
                          f"{data.get('retracted', 0)} memorie(s) and going back to the tools[/yellow]")
        elif kind == "unearned_claim":
            console.print("[yellow]! claimed an action without calling a tool — pushing back[/yellow]"
                          f"[dim] {data.get('answer', '')[:90]}[/dim]")
        elif kind == "evidence_judged" and verbose:
            # The refusal also prints as `ungrounded_claim` below, which is never quiet; this line
            # is here so the 3 seconds the check costs are visible even when it agrees.
            if data.get("held"):
                console.print("[dim]evidence: the output has what was asked[/dim]")
            else:
                console.print("[yellow]evidence: the output does not have what was asked[/yellow]")
        elif kind == "ungrounded_claim":
            console.print(f"[yellow]! answering with nothing to go on ({data.get('why', '?')}) — "
                          f"pushing back[/yellow][dim] {data.get('answer', '')[:90]}[/dim]")
        elif kind == "tool_start":
            console.print(f"[cyan]→ {data['name']}[/cyan] [dim]{_call_text(data['name'], data['args'], full=verbose)}[/dim]")
        elif kind == "tool_end":
            decision = data.get("decision")
            if verbose:
                out = data["output"].strip().splitlines()
                preview = "\n".join(out[:40]) + ("\n…" if len(out) > 40 else "")
                console.print(f"[{'green' if data['ok'] else 'red'}]{preview}[/]")
                console.print(f"[dim]  {data['name']}: {'ok' if data['ok'] else 'failed'}"
                              f"{f' · {decision}' if decision else ''} · {data.get('ms', 0):.0f} ms[/dim]")
            elif decision in {"deny", "declined"}:
                # Never silent: the user has to know a step was refused, or the answer that follows
                # looks like it simply chose not to bother.
                console.print(f"[red]  {data['name']}: {decision}[/red]")
    return on_event


def _runtime(verbose: bool = False, yes: bool = False):
    from mastisk.runtime import Runtime

    with console.status("Waking up…"):
        return Runtime.create(confirm=_auto_yes if yes else _confirm, ask=_ask_user,
                              on_event=_event_printer(verbose), verbose=verbose)


def _print_result(res) -> None:
    console.print(Markdown(res.answer))
    extra = []
    if res.learned_skill:
        extra.append(f"skill {res.learned_skill}")
    if res.lessons:
        extra.append(f"lesson: {', '.join(sorted(set(res.lessons)))} failed")
    console.print(f"[dim]{res.elapsed_s:.1f}s · {res.model_used} · {len(res.steps)} action(s)"
                  f"{' · ' + ', '.join(extra) if extra else ''}[/dim]")


# ------------------------------------------------------------------------------------------ chat
@app.callback(invoke_without_command=True)
def main(ctx: typer.Context, version: bool = typer.Option(False, "--version")) -> None:
    if version:
        console.print(f"mastisk {__version__}")
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        chat(verbose=False, yes=False, local=False)


HELP = """[bold]Commands[/bold]: /memory <query> · /recent · /stats · /sleep · /forget <id> · /mode strict|balanced|trusted
/verbose · /think · /reset (clear conversation) · /status · /unload · /exit"""
BYE = "[dim]bye — run `mastisk sleep` (or install the nightly service) to consolidate.[/dim]"


@app.command()
def chat(verbose: bool = typer.Option(False, "--verbose", "-v", help="Show decisions and tool output"),
         yes: bool = typer.Option(False, "--yes", help="Auto-approve actions (dangerous)"),
         local: bool = typer.Option(False, "--local",
                                    help="Load the models in this process instead of using the daemon")) -> None:
    """Interactive chat with the brain. Uses the resident daemon unless --local is given."""
    if local:
        _chat_local(verbose, yes)
        return

    from mastisk.client import DaemonClient, DaemonDown

    client = DaemonClient(load_config())
    try:
        client.require()
    except DaemonDown as e:
        console.print(f"[red]{e}[/red]")
        console.print('[dim]Or chat off the daemon (loads the models here):  mastisk chat --local[/dim]')
        raise typer.Exit(1) from None

    info = client.info()
    console.print(Panel.fit(f"[bold]Mastisk[/bold] {info.get('version', __version__)} · {info.get('model')} "
                            f"({info.get('device')}) · {info.get('active')} active memories · "
                            f"[green]daemon[/green]\n{HELP}", border_style="cyan"))
    if not info.get("llm_ok"):
        console.print(f"[red]{info.get('llm_why')}[/red] — run [bold]mastisk setup[/bold] or "
                      "[bold]mastisk doctor[/bold].")
    state = {"verbose": verbose}
    confirm = (lambda *a: True) if yes else _daemon_confirm
    try:
        while True:
            try:
                msg = console.input("[bold cyan]you ›[/] ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not msg:
                continue
            if msg.startswith("/"):
                if _slash_daemon(client, msg, state):
                    break
                continue
            try:
                payload = client.ask(msg, on_event=_event_printer(state["verbose"]), confirm=confirm,
                                     answer=_ask_user)
            except KeyboardInterrupt:
                # the HTTP call is abandoned here; the daemon still finishes the turn it started
                console.print("[yellow]interrupted[/yellow] [dim](the daemon finishes this turn)[/dim]")
                continue
            except Exception as e:  # noqa: BLE001  - a bad turn must not end the session
                console.print(f"[red]{_daemon_error(e)}[/red]")
                continue
            _print_payload(payload)
    finally:
        console.print(BYE)


def _chat_local(verbose: bool, yes: bool) -> None:
    """Chat with models loaded in this process — the pre-daemon path, kept as an escape hatch."""
    rt = _runtime(verbose, yes)
    ok, why = rt.llm.health()
    console.print(Panel.fit(f"[bold]Mastisk[/bold] {__version__} · {rt.cfg.llm.model} ({rt.cfg.llm.device}) · "
                            f"{rt.brain.stats()['active']} active memories · [yellow]local[/yellow]\n{HELP}",
                            border_style="cyan"))
    if not ok:
        console.print(f"[red]{why}[/red] — run [bold]mastisk setup[/bold] or [bold]mastisk doctor[/bold].")
    state = {"verbose": verbose}
    try:
        while True:
            try:
                msg = console.input("[bold cyan]you ›[/] ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not msg:
                continue
            if msg.startswith("/"):
                if _slash(rt, msg, state):
                    break
                continue
            rt.agent.on_event = _event_printer(state["verbose"])
            try:
                res = rt.agent.run(msg)
            except KeyboardInterrupt:
                console.print("[yellow]interrupted[/yellow]")
                continue
            _print_result(res)
    finally:
        rt.close()
        console.print(BYE)


def _slash(rt, msg: str, state: dict[str, Any]) -> bool:
    cmd, _, arg = msg.partition(" ")
    if cmd in {"/exit", "/quit", "/q"}:
        return True
    if cmd == "/memory":
        _show_recall(rt.brain, arg or "everything", 8)
    elif cmd == "/recent":
        _show_memories(rt.brain.recent(15))
    elif cmd == "/stats":
        console.print_json(json.dumps(rt.brain.stats(), default=str))
    elif cmd == "/sleep":
        with console.status("Sleeping…"):
            rep = rt.brain.sleep(rt.llm)
        console.print(rep.summary())
    elif cmd == "/forget" and arg:
        m = rt.brain.resolve(arg.strip())
        console.print("forgotten" if m and rt.brain.forget(m.id, hard=True) else "no such memory id")
    elif cmd == "/mode" and arg in {"strict", "balanced", "trusted"}:
        rt.cfg.safety.mode = arg  # type: ignore[assignment]
        console.print(f"safety mode: {arg}")
    elif cmd == "/verbose":
        state["verbose"] = not state["verbose"]
        console.print(f"verbose: {state['verbose']}")
    elif cmd == "/think":
        state["think"] = not state.get("think", False)
        rt.cfg.llm.think = state["think"]
        console.print(f"thinking: {state['think']}"
                      + ("  [dim](shown under /verbose; slower)[/dim]" if state["think"] else ""))
    elif cmd == "/reset":
        rt.agent.reset()
        console.print("conversation cleared (memories kept)")
    else:
        console.print(HELP)
    return False


def _daemon_error(e: Exception) -> str:
    """Turn an httpx failure into something a person can act on."""
    import httpx

    if isinstance(e, httpx.HTTPStatusError):
        try:
            return str(e.response.json().get("error") or e)
        except ValueError:
            return str(e)
    if isinstance(e, httpx.TransportError | OSError):
        return f"The daemon stopped answering ({e}). Restart it with:  mastisk start"
    return f"{e.__class__.__name__}: {e}"


def _show_memory_rows(rows: list[dict[str, Any]]) -> None:
    t = Table("id", "kind", "age", "imp", "uses", "content")
    for m in rows:
        t.add_row(m["id"][:8], m["kind"], m["age"], f"{m['importance']:.2f}", str(m["uses"]),
                  m["content"][:100].replace("\n", " "))
    console.print(t)


def _show_recall_rows(res: dict[str, Any]) -> None:
    t = Table("id", "kind", "score", "rel", "P(recall)", "content",
              title=f"{res.get('tier')} tier · {res.get('elapsed_ms', 0):.1f} ms")
    for r in res.get("items") or []:
        t.add_row(r["id"][:8], r["kind"], f"{r['score']:.2f}", f"{r['relevance']:.2f}",
                  f"{r['recall_prob']:.2f}",
                  r["content"][:90].replace("\n", " ") + (" [overshadowed]" if r.get("overshadowed") else ""))
    console.print(t)


def _slash_daemon(client, msg: str, state: dict[str, Any]) -> bool:
    """The same slash commands as `_slash`, served by the daemon instead of a local brain."""
    cmd, _, arg = msg.partition(" ")
    arg = arg.strip()
    if cmd in {"/exit", "/quit", "/q"}:
        return True
    try:
        if cmd == "/memory":
            _show_recall_rows(client.recall(arg or "everything", k=8, reinforce=False))
        elif cmd == "/recent":
            _show_memory_rows(client.recent(15))
        elif cmd == "/stats":
            console.print_json(json.dumps(client.stats(), default=str))
        elif cmd == "/sleep":
            with console.status("Sleeping…"):
                rep = client.sleep()
            console.print(rep.get("summary") or "")
            for err in rep.get("errors") or []:
                console.print(f"[yellow]{err}[/yellow]")
        elif cmd == "/forget" and arg:
            console.print("forgotten" if client.forget(arg).get("ok") else "no such memory id")
        elif cmd == "/mode" and arg in {"strict", "balanced", "trusted"}:
            console.print(f"safety mode: {client.set_mode(arg).get('mode')}")
        elif cmd == "/verbose":
            state["verbose"] = not state["verbose"]
            console.print(f"verbose: {state['verbose']}")
        elif cmd == "/think":
            state["think"] = not state.get("think", False)
            client.set_think(state["think"])
            console.print(f"thinking: {state['think']}"
                          + ("  [dim](shown under /verbose; slower)[/dim]" if state["think"] else ""))
        elif cmd == "/reset":
            client.reset()
            console.print("conversation cleared (memories kept)")
        elif cmd == "/unload":
            freed = client.unload().get("freed") or []
            console.print(f"released: {', '.join(freed)}" if freed else "nothing was loaded")
        elif cmd == "/status":
            st = client.status() or {}
            loaded = ", ".join(k for k, v in (st.get("models") or {}).items() if v) or "none (released)"
            console.print(f"[dim]pid {st.get('pid')} · up {st.get('uptime_s', 0):.0f}s · "
                          f"{st.get('requests')} request(s) · idle {st.get('idle_s', 0):.0f}s of "
                          f"{st.get('idle_unload_s')}s · resident: {loaded}[/dim]")
        else:
            console.print(HELP)
    except Exception as e:  # noqa: BLE001  - a failed command must not end the session
        console.print(f"[red]{_daemon_error(e)}[/red]")
    return False


def _daemon_confirm(tool: str, description: str, risk: str, reason: str) -> bool:
    console.print(Panel(f"[bold]{description}[/bold]\n[dim]{tool} · risk {risk} · {reason}[/dim]",
                        title="Mastisk wants to act", border_style="yellow"))
    try:
        return Confirm.ask("Allow?", default=False)
    except (EOFError, KeyboardInterrupt):
        return False


def _print_payload(payload: dict[str, Any]) -> None:
    console.print(Markdown(payload.get("answer") or "(no answer)"))
    bits = []
    if payload.get("elapsed_s") is not None:
        bits.append(f"{payload['elapsed_s']:.1f}s")
    if payload.get("model"):
        bits.append(str(payload["model"]))
    bits.append(f"{len(payload.get('steps') or [])} action(s)")
    if payload.get("learned_skill"):
        bits.append(f"skill {payload['learned_skill']}")
    if payload.get("lessons"):
        bits.append(f"lesson: {', '.join(sorted(set(payload['lessons'])))} failed")
    console.print(f"[dim]{' · '.join(bits)}[/dim]")


@app.command()
def ask(message: str = typer.Argument(..., help="What you want done"),
        verbose: bool = typer.Option(False, "--verbose", "-v"),
        yes: bool = typer.Option(False, "--yes", help="Auto-approve actions (dangerous)"),
        as_json: bool = typer.Option(False, "--json", help="Machine-readable output"),
        local: bool = typer.Option(False, "--local",
                                   help="Load the models in this process instead of using the daemon")) -> None:
    """One-shot request. Uses the resident daemon unless --local is given."""
    if local:
        rt = _runtime(verbose, yes)
        try:
            res = rt.agent.run(message)
            if as_json:
                print(json.dumps({"answer": res.answer, "model": res.model_used, "elapsed_s": res.elapsed_s,
                                  "decision": res.decision.__dict__ if res.decision else None,
                                  "steps": [{"tool": s.call.name, "args": s.call.arguments, "ok": s.result.ok}
                                            for s in res.steps]}, default=str))
            else:
                _print_result(res)
        finally:
            rt.close()
        return

    from mastisk.client import DaemonClient, DaemonDown

    client = DaemonClient(load_config())
    try:
        client.require()
    except DaemonDown as e:
        console.print(f"[red]{e}[/red]")
        console.print("[dim]Or run this one off the daemon with:  mastisk ask --local \"…\"[/dim]")
        raise typer.Exit(1) from None

    confirm = (lambda *a: True) if yes else _daemon_confirm
    payload = client.ask(message, on_event=None if as_json else _event_printer(verbose), confirm=confirm,
                         answer=_ask_user)
    if as_json:
        print(json.dumps(payload, default=str))
    else:
        _print_payload(payload)


# ------------------------------------------------------------------------------------------ daemon
def _daemon_record(cfg) -> dict[str, Any]:
    try:
        return json.loads(cfg.pid_path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


@app.command()
def start(port: int = typer.Option(0, help="Port to listen on (default: config)"),
          foreground: bool = typer.Option(False, "--foreground", "-f", help="Run here instead of detaching"),
          no_warm: bool = typer.Option(False, "--no-warm", help="Skip preloading; load on first question"),
          ) -> None:
    """Start the resident daemon: loads the brain and CPU models once and keeps them warm."""
    from mastisk.client import DaemonClient

    cfg = load_config()
    if port:
        cfg.daemon.port = port
    client = DaemonClient(cfg)
    if (st := client.status()) is not None:
        console.print(f"[yellow]Already running[/yellow] (pid {st.get('pid')}, port {cfg.daemon.port}).")
        raise typer.Exit(0)

    if foreground:
        _run_daemon(cfg.daemon.port, warm=not no_warm)
        return

    cfg.ensure_dirs()
    from mastisk.server import load_token

    load_token(cfg.home)  # exists before the first status poll, so it is authorised
    log_path = cfg.logs_dir / "daemon.log"
    args = [sys.executable, "-m", "mastisk", "daemon-run", "--port", str(cfg.daemon.port)]
    if no_warm:
        args.append("--no-warm")
    with open(log_path, "ab") as logf:
        proc = subprocess.Popen(args, stdout=logf, stderr=logf, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    cfg.pid_path.write_text(json.dumps({"pid": proc.pid, "port": cfg.daemon.port}))

    deadline = time.monotonic() + cfg.daemon.startup_timeout_s
    with console.status("Loading models…"):
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                console.print(f"[red]Daemon exited (code {proc.returncode}).[/red] See {log_path}")
                raise typer.Exit(1)
            if (st := client.status()) is not None:
                models = ", ".join(k for k, v in (st.get("models") or {}).items() if v) or "none yet"
                console.print(f"[green]Mastisk daemon ready[/green] — pid {proc.pid}, port {cfg.daemon.port}, "
                              f"resident: {models}")
                console.print(f"[dim]idle unload after {st.get('idle_unload_s')}s · logs {log_path}[/dim]")
                return
            time.sleep(0.5)
    console.print(f"[red]Timed out waiting for the daemon.[/red] See {log_path}")
    raise typer.Exit(1)


@app.command()
def stop() -> None:
    """Stop the resident daemon."""
    from mastisk.client import DaemonClient

    cfg = load_config()
    client = DaemonClient(cfg)
    if client.status() is None:
        console.print("[dim]No daemon running.[/dim]")
        cfg.pid_path.unlink(missing_ok=True)
        raise typer.Exit(0)
    client.shutdown()
    for _ in range(20):
        if client.status(timeout=0.5) is None:
            break
        time.sleep(0.25)
    cfg.pid_path.unlink(missing_ok=True)
    console.print("[green]Daemon stopped.[/green]")


@app.command()
def status() -> None:
    """Show daemon uptime, idle time and which models are resident."""
    from mastisk.client import DaemonClient

    cfg = load_config()
    st = DaemonClient(cfg).status()
    if st is None:
        console.print(f"[yellow]No daemon[/yellow] on 127.0.0.1:{cfg.daemon.port} — start one with "
                      "[bold]mastisk start[/bold].")
        raise typer.Exit(1)
    t = Table(show_header=False, box=None)
    t.add_row("pid", str(st.get("pid")))
    t.add_row("port", str(cfg.daemon.port))
    t.add_row("uptime", f"{st.get('uptime_s', 0):.0f}s")
    t.add_row("requests", str(st.get("requests")))
    t.add_row("idle", f"{st.get('idle_s', 0):.0f}s of {st.get('idle_unload_s')}s before unload")
    t.add_row("busy", "yes" if st.get("busy") else "no")
    loaded = [k for k, v in (st.get("models") or {}).items() if v]
    t.add_row("resident", ", ".join(loaded) if loaded else "[dim]none (released)[/dim]")
    console.print(t)


@app.command()
def unload() -> None:
    """Release the CPU models now, without stopping the daemon."""
    from mastisk.client import DaemonClient, DaemonDown

    client = DaemonClient(load_config())
    try:
        client.require()
    except DaemonDown as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from None
    res = client.unload()
    freed = res.get("freed") or []
    console.print(f"[green]Released:[/green] {', '.join(freed)}" if freed
                  else "[dim]Nothing was loaded.[/dim]")


def _run_daemon(port: int, warm: bool = True) -> None:
    from mastisk.agent.loop import deny_all
    from mastisk.runtime import Runtime
    from mastisk.server import load_token
    from mastisk.server import serve as run_server

    rt = Runtime.create(confirm=deny_all)
    load_token(rt.cfg.home)
    rt.cfg.daemon.port = port
    if warm:
        from mastisk.daemon import Daemon

        timings = Daemon(rt).warm()
        for name, secs in timings.items():
            console.print(f"loaded {name} in {secs:.1f}s")
    try:
        run_server(rt, port, resident=True)
    except KeyboardInterrupt:
        pass
    finally:
        rt.close()


@app.command("daemon-run", hidden=True)
def daemon_run(port: int = typer.Option(8765), no_warm: bool = typer.Option(False, "--no-warm")) -> None:
    """Internal: the resident process itself (use `mastisk start`)."""
    _run_daemon(port, warm=not no_warm)


# ------------------------------------------------------------------------------------------ setup / doctor
def _ollama_models(cfg) -> list[str]:
    return list(dict.fromkeys([cfg.llm.model, cfg.llm.fast_model]))


@app.command()
def setup(skip_models: bool = typer.Option(False, help="Don't pull LLMs or download CPU models"),
          refresh: bool = typer.Option(False, help="Rebuild day-0 knowledge")) -> None:
    """First run: write config, pull models, download CPU models, bootstrap day-0 knowledge."""
    cfg = load_config()
    path = write_default_config(cfg)
    console.print(f"config: {path}")
    cfg = load_config()
    from mastisk.llm import make_llm

    llm = make_llm(cfg.llm)
    if not skip_models and cfg.llm.provider == "ollama":
        if not _ollama_up(llm):
            console.print("[red]Ollama is not running.[/red] Install it (brew install ollama) and start it "
                          "(brew services start ollama), then re-run setup.")
            raise typer.Exit(1)
        for name in _ollama_models(cfg):
            if llm.has_model(name):
                console.print(f"[green]✓[/green] {name} already pulled")
                continue
            with Progress(TextColumn("[cyan]{task.description}"), BarColumn(), DownloadColumn(),
                          console=console) as prog:
                task = prog.add_task(f"pull {name}", total=None)

                def cb(status: str, done: int, total: int, task=task, prog=prog) -> None:
                    prog.update(task, completed=done, total=total or None)

                llm.pull(name, progress=cb)  # type: ignore[attr-defined]
            console.print(f"[green]✓[/green] {name}")
    from mastisk.memory import Brain

    with console.status("Loading CPU models (embedder, reranker, NLI) — first run downloads ~300 MB…"):
        brain = Brain.open(cfg)
        _warm(brain)
    if cfg.decision.enabled and not skip_models:
        with console.status("Loading Laya decision model (first run downloads ~0.8 GB)…"):
            from mastisk.agent.decision import Decider
            from mastisk.tools import build_registry

            dec = Decider(cfg, build_registry())
            ans = dec.ask_laya("check how much battery is left")
        console.print(f"[green]✓[/green] Laya decision model ({ans['intent']['choice'] if ans else 'unavailable'})"
                      if ans else f"[yellow]![/yellow] Laya unavailable: {dec._laya.failed if dec._laya else 'disabled'}"
                      " — the embedding router will decide instead.")
    from mastisk.knowledge import bootstrap
    from mastisk.tools import build_registry

    reg = build_registry(include_mac=sys.platform == "darwin")
    with Progress(TextColumn("[cyan]{task.description}"), BarColumn(), TextColumn("{task.completed}/{task.total}"),
                  console=console) as prog:
        tasks: dict[str, int] = {}

        def bcb(group: str, done: int, total: int) -> None:
            if group not in tasks:
                tasks[group] = prog.add_task(f"learn {group}", total=total)
            prog.update(tasks[group], completed=done)

        counts = bootstrap(brain, [(t.name, t.description) for t in reg.all()],
                           discover_commands=cfg.bootstrap.discover_path_commands,
                           max_commands=cfg.bootstrap.max_commands, refresh=refresh, progress=bcb)
    console.print(f"day-0 knowledge: {counts}")
    console.print(f"machine: {brain.store.kv_get('machine_profile')}")
    brain.close()
    console.print("[bold green]Ready.[/bold green] Run [bold]mastisk[/bold] to chat.")


def _ollama_up(llm) -> bool:
    try:
        llm.list_models()
        return True
    except Exception:  # noqa: BLE001
        return False


def _warm(brain) -> None:
    brain.embedder.embed_query("warm up")
    for model in (brain.reranker, brain.nli):
        if model is None:
            continue
        try:
            if hasattr(model, "relation"):
                model.relation("The sky is blue.", "The sky is not blue.")
            else:
                model.score("warm", ["up"])
        except Exception as e:  # noqa: BLE001
            console.print(f"[yellow]![/yellow] {type(model).__name__}: {e}")


@app.command()
def doctor() -> None:
    """Check every component and print what to fix."""
    cfg = load_config()
    table = Table("component", "status", "detail")

    def row(name: str, ok: bool | None, detail: str) -> None:
        table.add_row(name, {True: "[green]ok[/green]", False: "[red]fail[/red]", None: "[yellow]warn[/yellow]"}[ok],
                      detail)

    row("python", sys.version_info >= (3, 11), sys.version.split()[0])
    row("platform", sys.platform == "darwin" or None, f"{sys.platform} (mac tools {'on' if sys.platform == 'darwin' else 'off'})")
    row("config", cfg.config_path.exists() or None, str(cfg.config_path))
    from mastisk.llm import make_llm

    llm = make_llm(cfg.llm)
    ok, why = llm.health()
    row("main model", ok, why)
    row("fast model", llm.has_model(cfg.llm.fast_model) or None, cfg.llm.fast_model)
    row("device", True, f"{cfg.llm.device}" + (" (num_gpu=0)" if cfg.llm.device == "cpu" else ""))
    from mastisk.memory import Brain

    t0 = time.perf_counter()
    brain = Brain.open(cfg)
    row("embedder", "hash" not in brain.embedder.name or None, f"{brain.embedder.name} (loaded in {time.perf_counter() - t0:.1f}s)")
    try:
        if brain.reranker:
            brain.reranker.score("a", ["b"])
        row("reranker", bool(brain.reranker) or None, cfg.rerank.model if brain.reranker else "disabled")
    except Exception as e:  # noqa: BLE001
        row("reranker", None, str(e)[:80])
    if brain.nli:
        label, conf = brain.nli.relation("The meeting is on Monday.", "The meeting is on Friday.")
        row("NLI", label != "unknown" or None, f"{cfg.nli.model} → test pair: {label} ({conf:.2f})")
    else:
        row("NLI", None, "disabled")
    try:
        import importlib.util

        has_laya = importlib.util.find_spec("laya") is not None
    except Exception:  # noqa: BLE001
        has_laya = False
    row("Laya decision", (has_laya and cfg.decision.enabled) or None,
        cfg.decision.model if has_laya else 'not installed: pip install "mastisk-brain\\[decision]"')
    st = brain.stats()
    row("memory", True, f"{st['active']} active, {st['dormant']} dormant, hot {st['hot_tier']}, fts={st['keyword_index']}")
    from mastisk.knowledge import is_bootstrapped

    row("day-0 knowledge", is_bootstrapped(brain) or None, brain.store.kv_get("machine_profile", "not bootstrapped") or "")
    from mastisk import service

    row("nightly sleep", (service.status() == "installed and loaded") or None,
        service.status() if sys.platform == "darwin" else "n/a")
    row("web search", cfg.web.enabled or None, "ddgs" if shutil.which("python3") else "")
    brain.close()
    console.print(table)


@app.command()
def bootstrap(refresh: bool = typer.Option(False, help="Forget and rebuild day-0 knowledge")) -> None:
    """(Re)learn this Mac: profile, how-tos, command catalog, self-knowledge."""
    from mastisk.knowledge import bootstrap as do_bootstrap
    from mastisk.memory import Brain
    from mastisk.tools import build_registry

    cfg = load_config()
    brain = Brain.open(cfg, with_reranker=False, with_nli=False)
    reg = build_registry(include_mac=sys.platform == "darwin")
    with console.status("Learning this machine…"):
        counts = do_bootstrap(brain, [(t.name, t.description) for t in reg.all()], refresh=refresh,
                              discover_commands=cfg.bootstrap.discover_path_commands,
                              max_commands=cfg.bootstrap.max_commands)
    console.print(counts)
    brain.close()


@app.command()
def sleep(quiet: bool = typer.Option(False, "--quiet")) -> None:
    """Run one sleep cycle: consolidate episodes, resolve contradictions, forget, purge."""
    from mastisk.llm import make_llm
    from mastisk.log import setup_logging
    from mastisk.memory import Brain

    cfg = load_config()
    setup_logging(cfg.logs_dir)
    brain = Brain.open(cfg)
    rep = brain.sleep(make_llm(cfg.llm))
    if not quiet:
        console.print(rep.summary())
        for e in rep.errors:
            console.print(f"[yellow]{e}[/yellow]")
    brain.close()


# ------------------------------------------------------------------------------------------ memory
def _show_memories(mems) -> None:
    t = Table("id", "kind", "age", "imp", "uses", "content")
    for m in mems:
        t.add_row(m.id[:8], m.kind.value, m.age_text(), f"{m.importance:.2f}", str(m.access_count),
                  m.content[:100].replace("\n", " "))
    console.print(t)


def _show_recall(brain, query: str, k: int) -> None:
    res = brain.recall(query, k=k, reinforce=False)
    t = Table("id", "kind", "score", "rel", "P(recall)", "content", title=f"{res.tier} tier · {res.elapsed_ms:.1f} ms")
    for r in res.items:
        t.add_row(r.memory.id[:8], r.memory.kind.value, f"{r.score:.2f}", f"{r.relevance:.2f}",
                  f"{r.recall_prob:.2f}", r.memory.content[:90].replace("\n", " ") + (" [overshadowed]" if r.overshadowed else ""))
    console.print(t)


def _brain():
    from mastisk.memory import Brain

    return Brain.open(load_config())


@memory_app.command("stats")
def memory_stats() -> None:
    b = _brain()
    console.print_json(json.dumps(b.stats(), default=str))
    b.close()


@memory_app.command("search")
def memory_search(query: str, k: int = 8) -> None:
    b = _brain()
    _show_recall(b, query, k)
    b.close()


@memory_app.command("recent")
def memory_recent(n: int = 20) -> None:
    b = _brain()
    _show_memories(b.recent(n))
    b.close()


@memory_app.command("add")
def memory_add(content: str, kind: str = typer.Option("semantic"), pin: bool = False) -> None:
    from mastisk.memory import Kind

    b = _brain()
    m, action = b.remember(content, Kind(kind), source="user_explicit", pinned=pin)
    console.print(f"{action}: {m.id[:8]}")
    b.close()


@memory_app.command("forget")
def memory_forget(mem_id: str, hard: bool = typer.Option(True)) -> None:
    b = _brain()
    m = b.resolve(mem_id)
    console.print("forgotten" if m and b.forget(m.id, hard=hard) else "no unique memory with that id")
    b.close()


@memory_app.command("pin")
def memory_pin(mem_id: str, unpin: bool = False) -> None:
    b = _brain()
    m = b.resolve(mem_id)
    console.print("ok" if m and b.pin(m.id, not unpin) else "no unique memory with that id")
    b.close()


@memory_app.command("audit")
def memory_audit(n: int = 20) -> None:
    """Show the most recent tool calls and safety decisions."""
    b = _brain()
    t = Table("when", "tool", "decision", "ok", "args")
    for r in b.store.audit_tail(n):
        t.add_row(time.strftime("%m-%d %H:%M", time.localtime(r["ts"])), r["tool"], r["decision"],
                  {1: "✓", 0: "✗"}.get(r["ok"], "-"), r["args"][:80])
    console.print(t)
    b.close()


# ------------------------------------------------------------------------------------------ service / serve
@service_app.command("install")
def service_install(hour: int = 3, minute: int = 17) -> None:
    from mastisk import service

    cfg = load_config()
    path = service.install(hour, minute, cfg.logs_dir)
    console.print(f"installed {path}: sleeps nightly at {hour:02d}:{minute:02d}")


@service_app.command("uninstall")
def service_uninstall() -> None:
    from mastisk import service

    console.print("removed" if service.uninstall() else "not installed")


@service_app.command("status")
def service_status() -> None:
    from mastisk import service

    console.print(service.status())


@app.command()
def serve(port: int = 8765) -> None:
    """Local HTTP API for other agents (127.0.0.1, bearer token in ~/.mastisk-brain/api_token)."""
    from mastisk.agent.loop import deny_all
    from mastisk.runtime import Runtime
    from mastisk.server import load_token
    from mastisk.server import serve as run_server

    rt = Runtime.create(confirm=deny_all)
    console.print(f"Mastisk API on http://127.0.0.1:{port}  token: {rt.cfg.home / 'api_token'}")
    load_token(rt.cfg.home)
    try:
        run_server(rt, port)
    except KeyboardInterrupt:
        pass
    finally:
        rt.close()


@app.command("open-logs")
def open_logs() -> None:
    """Open the log folder."""
    cfg = load_config()
    subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", str(cfg.logs_dir)], check=False)
