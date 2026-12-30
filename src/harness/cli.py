"""Rich CLI interface for the full Anthropic-grade AI Agent Harness Engine."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from harness.config import HarnessConfig, ProviderType
from harness.memory.git_ops import GitCheckpointManager
from harness.memory.project_rules import load_project_rules
from harness.memory.store import OutOfContextMemory
from harness.orchestrator import HarnessOrchestrator, PipelineReport
from harness.session.events import DurableSessionLog, TelemetryLedger

app = typer.Typer(
    name="caltra",
    help="Caltra — Cross-platform AI Agent Harness Engine (4-Role Pipeline, Worktrees, MCP, LSP, Evals & Desktop Studio)",
    no_args_is_help=True,
)
console = Console()


def _make_live_logger() -> Any:
    """Render clean, real-time harness lifecycle events to the Rich console."""

    def _on_event(event: str, data: dict[str, Any]) -> None:
        if event == "phase_start":
            console.print(
                f"\n[bold cyan]▶ PHASE START:[/bold cyan] [bold]{str(data['phase']).upper()}[/bold] "
                f"(model=[yellow]{data['model']}[/yellow])"
            )
        elif event == "phase_complete":
            console.print(
                f"[bold green]✔ PHASE COMPLETE:[/bold green] {data['phase']} "
                f"(tokens={data.get('tokens', 0):,})"
            )
        elif event == "contract_negotiation":
            console.print(
                f"\n  [bold yellow]🤝 SPRINT CONTRACT NEGOTIATION:[/bold yellow] "
                f"Sprint #{data['sprint']} ({data['feature_id']}) — Generator <-> Evaluator sign-off"
            )
        elif event == "sprint_start":
            wt_tag = " [PARALLEL WORKTREE]" if data.get("worktree") else ""
            neg_tag = "Signed Contract" if data.get("negotiated") else "Static Contract"
            console.print(
                Panel(
                    f"[bold]Feature:[/bold] {data['feature_id']} — {data['title']}\n"
                    f"[bold]Attempt:[/bold] #{data['attempt']}  |  "
                    f"[bold]Model:[/bold] {data['generator_model']}  |  [bold]{neg_tag}[/bold]",
                    title=f"[bold magenta]SPRINT #{data['sprint']} — GENERATOR SHIFT{wt_tag}[/bold magenta]",
                    border_style="magenta",
                )
            )
        elif event == "evaluation_start":
            judges = data.get("judges", 1)
            j_str = f"{judges}-Judge Voting Panel" if judges and int(judges) > 1 else "Single Judge"
            console.print(
                f"  [bold blue]⚖ ADVERSARIAL QA AUDIT ({j_str}):[/bold blue] {data['feature_id']} "
                f"(evaluator=[yellow]{data['evaluator_model']}[/yellow], read-only isolated context)"
            )
        elif event == "assistant_thinking":
            snippet = str(data.get("thinking", "")).replace("\n", " ")[:90]
            console.print(f"    [dim italic]💭 [{data.get('role')}] thinking: {snippet}...[/dim italic]")
        elif event == "tool_call":
            role = data.get("role", "")
            tool = data.get("tool", "")
            args_preview = ", ".join(f"{k}={repr(v)[:42]}" for k, v in (data.get("args") or {}).items())
            console.print(f"    [dim][{role}] tool ->[/dim] [cyan]{tool}[/cyan]({args_preview})")
        elif event == "hook_blocked":
            console.print(
                f"    [bold red]🛡 HOOK BLOCKED {data.get('tool')}:[/bold red] {data.get('reason')}"
            )
        elif event == "context_compacted":
            console.print(
                f"    [bold yellow]🗜 CONTEXT COMPACTED[/bold yellow] "
                f"(role={data.get('role')}, turn={data.get('turn')})"
            )
        elif event == "sprint_passed":
            console.print(
                f"  [bold green]✔ QA APPROVED {data['feature_id']}[/bold green] "
                f"| Weighted Score: [bold]{data['score']}/10[/bold] "
                f"| Git Checkpoint: [green]{data.get('commit_sha') or 'n/a'}[/green]"
            )
        elif event == "sprint_rejected":
            console.print(
                f"  [bold red]✖ QA REJECTED {data['feature_id']}[/bold red] "
                f"| Score: [bold]{data['score']}/10[/bold] -> Next status: [yellow]{data['next_status']}[/yellow]"
            )
            for defect in data.get("defects", []):
                console.print(f"      [red]• {defect}[/red]")

    return _on_event


def _resolve_config(
    config_path: Path | None,
    provider: ProviderType | None,
    model: str | None,
    parallel_workers: int | None = None,
    voting_judges: int | None = None,
) -> HarnessConfig:
    cfg = HarnessConfig.load(config_path)
    if provider:
        default_models: dict[ProviderType, str] = {
            "anthropic": "claude-sonnet-4-6",
            "gemini": "gemini-2.5-pro",
            "openai": "gpt-4.1",
            "ollama": "qwen2.5-coder:14b",
            "mock": "mock-harness-demo",
        }
        cfg = cfg.with_single_provider(provider, model or default_models[provider])
    elif model:
        cfg = cfg.with_single_provider(cfg.roles.generator.provider, model)

    if parallel_workers is not None:
        cfg.harness.parallel_worktree_workers = max(1, parallel_workers)
    if voting_judges is not None:
        cfg.harness.evaluator_voting_judges = max(1, voting_judges)
    return cfg


def _print_pipeline_summary(report: PipelineReport) -> None:
    table = Table(title=f"Harness Execution Report — {report.project_name}")
    table.add_column("Sprint", justify="right", style="cyan")
    table.add_column("Feature", style="bold")
    table.add_column("Contract")
    table.add_column("Model", style="yellow")
    table.add_column("Verdict")
    table.add_column("QA Score", justify="right")
    table.add_column("Commit", style="green")
    table.add_column("Tokens", justify="right")

    for o in report.outcomes:
        verdict_str = "[green]PASS[/green]" if o.passed else "[red]REJECT (RETRY)[/red]"
        contract_str = "Signed" if o.negotiated_contract else "Static"
        table.add_row(
            str(o.sprint_number),
            f"{o.feature_id}: {o.feature_title}",
            contract_str,
            o.model_used or "-",
            verdict_str,
            f"{o.weighted_score:.2f}/10",
            o.commit_sha or "-",
            f"{o.tokens_used:,}",
        )

    console.print()
    console.print(table)
    status_badge = (
        "[bold green]ALL FEATURES PASSING[/bold green]"
        if report.completed_all
        else "[bold yellow]PARTIAL / INCOMPLETE[/bold yellow]"
    )
    console.print(
        f"\nStatus: {status_badge} | Features: {report.passing_features}/{report.total_features} passing "
        f"| Sprints: {report.sprints_executed} | Total Tokens: {report.total_tokens_used:,} "
        f"| Est. Cost: ${report.estimated_cost_usd:.4f}\n"
        f"Artifacts: [underline]{report.workspace / '.harness'}[/underline]"
    )


@app.command("init-config")
def init_config(
    output: Annotated[Path, typer.Option("--output", "-o", help="Path to write harness.toml")] = Path(
        "harness.toml"
    ),
    force: Annotated[bool, typer.Option("--force", help="Overwrite if file exists")] = False,
) -> None:
    """Create a starter harness.toml configuration file with full Anthropic options."""
    if output.exists() and not force:
        console.print(f"[yellow]{output} already exists. Pass --force to overwrite.[/yellow]")
        raise typer.Exit(1)

    template_src = Path(__file__).resolve().parents[2] / "harness.example.toml"
    if template_src.exists():
        shutil.copyfile(template_src, output)
    else:
        cfg = HarnessConfig()
        output.write_text(f"# Generated Agent Harness Config\n# {cfg.model_dump_json(indent=2)}\n", encoding="utf-8")
    console.print(f"[bold green]✔ Wrote configuration template to {output}[/bold green]")


@app.command("run")
def run_cmd(
    goal: Annotated[str, typer.Argument(help="High-level product or engineering specification")],
    workspace: Annotated[Path, typer.Option("--workspace", "-w", help="Target project directory")] = Path(
        "./workspace"
    ),
    config: Annotated[Path | None, typer.Option("--config", "-c", help="Path to harness.toml")] = None,
    provider: Annotated[
        ProviderType | None,
        typer.Option("--provider", "-p", help="Override LLM provider (anthropic|gemini|openai|ollama)"),
    ] = None,
    model: Annotated[str | None, typer.Option("--model", "-m", help="Override model name")] = None,
    parallel: Annotated[
        int | None,
        typer.Option("--parallel", "-j", help="Run independent features concurrently in N Git Worktrees"),
    ] = None,
    judges: Annotated[
        int | None,
        typer.Option("--judges", help="Run N parallel Adversarial Evaluator judges with consensus voting"),
    ] = None,
) -> None:
    """Run the full Pipeline: Planner -> Initializer -> Contract Negotiation -> Generator <-> Adversarial QA."""
    cfg = _resolve_config(config, provider, model, parallel_workers=parallel, voting_judges=judges)
    orchestrator = HarnessOrchestrator(workspace, cfg, on_event=_make_live_logger())
    report = asyncio.run(orchestrator.run_full_pipeline(goal))
    _print_pipeline_summary(report)


@app.command("plan")
def plan_cmd(
    goal: Annotated[str, typer.Argument(help="High-level goal to decompose into spec.md & feature_list.json")],
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path("./workspace"),
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    provider: Annotated[ProviderType | None, typer.Option("--provider", "-p")] = None,
    model: Annotated[str | None, typer.Option("--model", "-m")] = None,
) -> None:
    """Run ONLY Role 1 (Planner) so you can review/edit .harness/spec.md & feature_list.json before coding."""
    cfg = _resolve_config(config, provider, model)
    orchestrator = HarnessOrchestrator(workspace, cfg, on_event=_make_live_logger())
    artifact, _ = asyncio.run(orchestrator.run_planning_phase(goal))
    console.print(
        f"\n[green]✔ Planned {len(artifact.features)} atomic features in {workspace / '.harness'}[/green]"
    )


@app.command("bootstrap")
def bootstrap_cmd(
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path("./workspace"),
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    provider: Annotated[ProviderType | None, typer.Option("--provider", "-p")] = None,
    model: Annotated[str | None, typer.Option("--model", "-m")] = None,
) -> None:
    """Run ONLY Role 2 (Initializer) on an already-planned workspace."""
    cfg = _resolve_config(config, provider, model)
    orchestrator = HarnessOrchestrator(workspace, cfg, on_event=_make_live_logger())
    asyncio.run(orchestrator.run_initialization_phase())


@app.command("step")
def step_cmd(
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path("./workspace"),
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    provider: Annotated[ProviderType | None, typer.Option("--provider", "-p")] = None,
    model: Annotated[str | None, typer.Option("--model", "-m")] = None,
    judges: Annotated[int | None, typer.Option("--judges")] = None,
) -> None:
    """Execute a SINGLE Shift-Change Sprint (Contract Negotiation + Generator + Adversarial QA)."""
    cfg = _resolve_config(config, provider, model, voting_judges=judges)
    orchestrator = HarnessOrchestrator(workspace, cfg, on_event=_make_live_logger())
    outcome = asyncio.run(orchestrator.run_next_sprint())
    if outcome is None:
        console.print("[bold green]No runnable features remaining (all passing or blocked).[/bold green]")


@app.command("evaluate")
def evaluate_cmd(
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path("./workspace"),
    feature_id: Annotated[str | None, typer.Option("--feature", "-f", help="Specific Feature ID")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    provider: Annotated[ProviderType | None, typer.Option("--provider", "-p")] = None,
    model: Annotated[str | None, typer.Option("--model", "-m")] = None,
) -> None:
    """Run Role 4 (Adversarial Evaluator) standalone against the current workspace git diff."""
    cfg = _resolve_config(config, provider, model)
    orchestrator = HarnessOrchestrator(workspace, cfg, on_event=_make_live_logger())
    verdict = asyncio.run(orchestrator.evaluate_feature_now(feature_id))
    console.print_json(verdict.model_dump_json(indent=2))


@app.command("status")
def status_cmd(
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path("./workspace"),
) -> None:
    """Inspect out-of-context memory (.harness/feature_list.json), Telemetry, Rules, and Git checkpoints."""
    memory = OutOfContextMemory(workspace)
    if not memory.is_initialized():
        console.print(f"[yellow]Workspace '{workspace}' has no .harness/feature_list.json yet.[/yellow]")
        raise typer.Exit(1)

    artifact = memory.load_feature_list()
    git = GitCheckpointManager(workspace)
    telem = TelemetryLedger(memory.harness_dir).summary()

    table = Table(title=f"Out-of-Context Feature Tracker — {artifact.project_name}")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Pri", justify="right")
    table.add_column("Cmplx")
    table.add_column("Status")
    table.add_column("Tries", justify="right")
    table.add_column("Deps")
    table.add_column("Title", style="bold")
    table.add_column("Commit", style="green")

    badge_map = {
        "passing": "[bold green]PASSING[/bold green]",
        "failing": "[yellow]FAILING[/yellow]",
        "in_progress": "[cyan]IN_PROGRESS[/cyan]",
        "blocked": "[bold red]BLOCKED[/bold red]",
    }

    for f in artifact.features:
        table.add_row(
            f.id,
            str(f.priority),
            f.complexity,
            badge_map.get(f.status, f.status),
            str(f.attempts),
            ",".join(f.dependencies) or "-",
            f.title,
            f.commit_sha or "-",
        )

    console.print(table)
    rules_loaded = "Detected" if load_project_rules(workspace) else "None (create HARNESS.md or CLAUDE.md)"
    console.print(
        Panel(
            f"Sessions: [bold]{telem['sessions']}[/bold] | "
            f"Input Tokens: [cyan]{telem['total_input_tokens']:,}[/cyan] | "
            f"Output Tokens: [cyan]{telem['total_output_tokens']:,}[/cyan] | "
            f"Thinking Tokens: [magenta]{telem['total_thinking_tokens']:,}[/magenta] | "
            f"Compactions: {telem['total_compactions']} | "
            f"Est. Cost: [green]${telem['total_estimated_cost_usd']:.4f}[/green]\n"
            f"Project Rules: {rules_loaded}",
            title="Managed Agents Telemetry & Rules",
            border_style="blue",
        )
    )
    console.print(Panel(git.recent_log(), title="Recent Git Checkpoints", border_style="green"))


@app.command("telemetry")
def telemetry_cmd(
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path("./workspace"),
) -> None:
    """Display per-session token, Extended Thinking, compaction, and USD cost ledger."""
    ledger = TelemetryLedger(workspace.resolve() / ".harness")
    entries = ledger.load_all()
    if not entries:
        console.print("[yellow]No telemetry entries recorded yet.[/yellow]")
        raise typer.Exit(0)

    table = Table(title=f"Session Telemetry Ledger ({workspace})")
    table.add_column("#", justify="right", style="dim")
    table.add_column("Role", style="cyan")
    table.add_column("Feature")
    table.add_column("Model", style="yellow")
    table.add_column("Turns", justify="right")
    table.add_column("In Tok", justify="right")
    table.add_column("Out Tok", justify="right")
    table.add_column("Think Tok", justify="right", style="magenta")
    table.add_column("Cost USD", justify="right", style="green")

    for idx, e in enumerate(entries, 1):
        table.add_row(
            str(idx),
            e.role,
            e.feature_id or "-",
            e.model,
            str(e.turns),
            f"{e.input_tokens:,}",
            f"{e.output_tokens:,}",
            f"{e.thinking_tokens:,}",
            f"${e.estimated_cost_usd:.4f}",
        )
    console.print(table)


@app.command("inspect-session")
def inspect_session_cmd(
    log_file: Annotated[Path, typer.Argument(help="Path to .harness/logs/<session>.jsonl")],
) -> None:
    """Replay and inspect a decoupled Managed Agents durable event stream (.jsonl)."""
    events = DurableSessionLog.load_events(log_file)
    if not events:
        console.print(f"[red]No events found in {log_file}[/red]")
        raise typer.Exit(1)

    meta, reconstructed = DurableSessionLog.reconstruct_messages(log_file)
    table = Table(title=f"Durable Session Event Stream — {log_file.name}")
    table.add_column("Seq", justify="right", style="cyan")
    table.add_column("Timestamp", style="dim")
    table.add_column("Role", style="yellow")
    table.add_column("Event Type", style="bold")

    for evt in events:
        table.add_row(str(evt.seq), evt.ts, evt.role_name, evt.event_type)

    console.print(table)
    console.print(
        f"Reconstructed Crash-Recovery Transcript: [bold]{len(reconstructed)}[/bold] messages "
        f"(model={meta.get('model', 'unknown')})"
    )


@app.command("web")
def web_cmd(
    host: Annotated[str, typer.Option("--host", help="Bind address (default local-only 127.0.0.1)")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Web UI port (matches DeepSeek Harness default 3080)")] = 3080,
    no_open: Annotated[bool, typer.Option("--no-open", help="Do not automatically open the browser")] = False,
) -> None:
    """Launch the DeepSeek-Harness-inspired Web UI Studio at http://127.0.0.1:3080."""
    import threading
    import webbrowser
    import uvicorn
    from harness.web.server import create_app

    url = f"http://{host}:{port}"
    console.print(
        Panel(
            f"[bold cyan]Caltra — AI Agent Harness[/bold cyan]\n"
            f"URL: [underline]{url}[/underline]\n"
            f"Workspace root: [dim]{Path.cwd().resolve()}[/dim]",
            border_style="cyan",
        )
    )
    if not no_open and host in ("127.0.0.1", "localhost"):
        threading.Timer(0.9, lambda: webbrowser.open(url)).start()

    fastapi_app = create_app(base_dir=Path.cwd())
    uvicorn.run(fastapi_app, host=host, port=port, log_level="info")


@app.command("acp")
def acp_cmd(
    workspace: Annotated[
        Path, typer.Option("--workspace", "-w", help="Workspace directory for ACP session")
    ] = Path("."),
    config: Annotated[Path | None, typer.Option("--config", "-c", help="Path to harness.toml")] = None,
) -> None:
    """Start a headless Agent Client Protocol (ACP) JSON-RPC 2.0 server over stdio."""
    from harness.acp.server import ACPServer

    cfg = HarnessConfig.load(config)
    server = ACPServer(workspace, cfg)
    asyncio.run(server.serve_stdio())


@app.command("eval")
def eval_cmd(
    suite: Annotated[
        Path | None, typer.Option("--suite", "-s", help="Path to custom eval suite (.json or .toml)")
    ] = None,
    workspace: Annotated[
        Path, typer.Option("--workspace", "-w", help="Workspace directory storing .harness/evals reports")
    ] = Path("."),
    config: Annotated[Path | None, typer.Option("--config", "-c", help="Path to harness.toml")] = None,
    provider: Annotated[ProviderType | None, typer.Option("--provider", "-p")] = None,
    model: Annotated[str | None, typer.Option("--model", "-m")] = None,
    compare: Annotated[
        Path | None, typer.Option("--compare", help="Optional baseline report JSON to compare against")
    ] = None,
) -> None:
    """Run benchmark evaluation tasks and compute pass@1, latency, token usage & cost."""
    from harness.evals.runner import (
        BUILTIN_EVAL_TASKS,
        EvalSuiteReport,
        compare_eval_reports,
        load_eval_suite,
        run_eval_suite,
    )

    cfg = _resolve_config(config, provider, model)
    if suite is not None:
        suite_name, tasks = load_eval_suite(suite)
    else:
        suite_name, tasks = "builtin", BUILTIN_EVAL_TASKS

    report = asyncio.run(
        run_eval_suite(
            tasks,
            cfg,
            suite_name=suite_name,
            output_dir=workspace.resolve() / ".harness" / "evals",
        )
    )
    table = Table(title=f"Eval Suite: {report.suite_name} ({report.provider}/{report.model})")
    table.add_column("ID", style="cyan")
    table.add_column("Title")
    table.add_column("Result")
    table.add_column("Time", justify="right")
    table.add_column("Turns", justify="right")
    table.add_column("Cost USD", justify="right")
    for r in report.results:
        badge = "[bold green]PASS[/bold green]" if r.passed else "[bold red]FAIL[/bold red]"
        table.add_row(r.task_id, r.title, badge, f"{r.duration_sec:.2f}s", str(r.turns), f"${r.estimated_cost_usd:.4f}")
    console.print(table)
    console.print(
        f"Summary: [bold]{report.passed_tasks}/{report.total_tasks}[/bold] passed "
        f"(pass@1={report.pass_rate * 100:.1f}%, cost=${report.total_cost_usd:.4f})"
    )
    if compare is not None and compare.is_file():
        baseline = EvalSuiteReport.model_validate_json(compare.read_text(encoding="utf-8"))
        diff = compare_eval_reports(baseline, report)
        console.print_json(data=diff)


@app.command("schedule")
def schedule_cmd(
    action: Annotated[str, typer.Argument(help="list | add | remove")] = "list",
    name: Annotated[str, typer.Option("--name", "-n")] = "Nightly Health Check",
    workspace_id: Annotated[str, typer.Option("--workspace-id")] = "default",
    prompt: Annotated[str, typer.Option("--prompt", "-p")] = "Run tests and summarize issues.",
    interval_minutes: Annotated[int, typer.Option("--interval", "-i")] = 60,
    job_id: Annotated[str | None, typer.Option("--id")] = None,
    storage: Annotated[Path, typer.Option("--storage")] = Path(".harness/schedules.json"),
) -> None:
    """Manage recurring background automation tasks (`list`, `add`, `remove`)."""
    from harness.core.scheduler import BackgroundScheduler

    sched = BackgroundScheduler(storage)
    act = action.lower().strip()
    if act == "list":
        jobs = sched.list_jobs()
        if not jobs:
            console.print("[dim]No scheduled tasks configured.[/dim]")
            return
        for j in jobs:
            console.print(
                f"- [{j.id}] {j.name} (every {j.interval_minutes}m, enabled={j.enabled}, status={j.last_status})"
            )
    elif act == "add":
        created = sched.add_job(
            name=name,
            workspace_id=workspace_id,
            prompt=prompt,
            interval_minutes=interval_minutes,
        )
        console.print(f"[green]Added schedule {created.id}: {created.name}[/green]")
    elif act == "remove":
        if not job_id:
            console.print("[red]Pass --id <job_id> to remove a schedule.[/red]")
            raise typer.Exit(1)
        removed = sched.delete_job(job_id)
        console.print(f"Removed={removed}")
    else:
        console.print(f"[red]Unknown schedule action: {action}[/red]")
        raise typer.Exit(1)
