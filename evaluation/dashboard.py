import os
import sys
import sqlite3
from datetime import datetime

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from evaluation.logger import get_topic_averages, get_all_turns

console = Console()

PASS_THRESHOLD = int(os.getenv("PASS_THRESHOLD", 7))
GATEWAY_DB = os.path.join(os.path.dirname(__file__), "../gateway/gateway_log.db")


def show_topic_breakdown():
    """Table: topic → avg score → attempts → status."""
    averages = get_topic_averages()

    if not averages:
        console.print("[dim]No data yet. Complete a session first.[/dim]")
        return

    table = Table(
        title="Performance by topic (weakest first)",
        box=box.ROUNDED,
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Topic",         style="bold", min_width=20)
    table.add_column("Avg score",     justify="center", min_width=10)
    table.add_column("Attempts",      justify="center", min_width=10)
    table.add_column("Best",          justify="center", min_width=8)
    table.add_column("Status",        justify="center", min_width=12)

    for row in averages:
        avg = round(row["avg_score"], 1)
        status = "Strong" if avg >= PASS_THRESHOLD else "Needs work"
        score_colour = "green" if avg >= PASS_THRESHOLD else "yellow" if avg >= 5 else "red"
        table.add_row(
            row["topic"],
            f"[{score_colour}]{avg}[/{score_colour}]",
            str(row["attempts"]),
            str(row["best_score"]),
            status,
        )

    console.print(table)


def show_recent_turns(n: int = 10):
    """Shows the last N answer attempts with scores."""
    turns = get_all_turns()[:n]

    if not turns:
        return

    table = Table(
        title=f"Last {len(turns)} attempts",
        box=box.SIMPLE,
        show_header=True,
        header_style="bold",
    )
    table.add_column("Time",     min_width=12, style="dim")
    table.add_column("Topic",    min_width=16)
    table.add_column("Score",    justify="center", min_width=8)
    table.add_column("Feedback", min_width=40)

    for t in turns:
        score = t["score"]
        colour = "green" if score >= PASS_THRESHOLD else "yellow" if score >= 5 else "red"
        ts = t["timestamp"][:16].replace("T", " ")
        table.add_row(
            ts,
            t["topic"],
            f"[{colour}]{score}[/{colour}]",
            t["feedback"][:80] + ("…" if len(t["feedback"]) > 80 else ""),
        )

    console.print(table)


def show_gateway_costs():
    """Reads the gateway log and shows spending summary."""
    if not os.path.exists(GATEWAY_DB):
        console.print("Gateway log not found. Start the gateway to see cost data.")
        return

    conn = sqlite3.connect(GATEWAY_DB)
    rows = conn.execute("""
        SELECT model, COUNT(*) as calls, SUM(total_tokens) as tokens,
               SUM(estimated_cost_usd) as cost
        FROM gateway_log GROUP BY model ORDER BY cost DESC
    """).fetchall()
    total_cost = conn.execute(
        "SELECT SUM(estimated_cost_usd) FROM gateway_log"
    ).fetchone()[0] or 0
    conn.close()

    table = Table(
        title="API cost breakdown",
        box=box.ROUNDED,
        header_style="bold cyan",
    )
    table.add_column("Model",   min_width=16)
    table.add_column("Calls",   justify="center")
    table.add_column("Tokens",  justify="right")
    table.add_column("Cost",    justify="right")

    for r in rows:
        table.add_row(r[0], str(r[1]), f"{r[2]:,}", f"${r[3]:.5f}")

    console.print(table)
    console.print(f"Total estimated spend: ${total_cost:.5f}\n")


def show_judge_calibration():
    """Shows judge-vs-human agreement metrics if a calibration report exists."""
    report_path = os.path.join(os.path.dirname(__file__), "calibration_report.json")
    if not os.path.exists(report_path):
        console.print(
            "[dim]No calibration report found. Run "
            "`python evaluation/calibration.py` to validate the judge "
            "against the hand-labeled gold set.[/dim]"
        )
        return

    import json
    with open(report_path) as f:
        report = json.load(f)

    if report.get("dry_run"):
        console.print(
            "[yellow]Last calibration run was --dry-run (fake scorer, no "
            "real judge calls). Re-run without --dry-run for a real "
            "report.[/yellow]"
        )
        return

    m = report["metrics"]
    table = Table(
        title="Judge calibration (vs. hand-labeled gold set)",
        box=box.ROUNDED,
        show_header=False,
        header_style="bold cyan",
    )
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("Items in gold set", str(m["n_items"]))
    table.add_row("Exact match rate", f"{m['exact_match_rate']*100:.1f}%")
    table.add_row("Within ±1 match rate", f"{m['within_1_match_rate']*100:.1f}%")
    table.add_row("Mean absolute error", str(m["mean_absolute_error"]))
    spearman = m.get("spearman_correlation")
    table.add_row("Spearman correlation", "n/a" if spearman is None else str(spearman))
    table.add_row("Run-to-run stdev", str(m["avg_run_to_run_stdev"]))

    biased_pairs = [f for f in m["length_bias_checks"] if f["length_bias_detected"]]
    bias_status = (
        f"[red]{len(biased_pairs)}/{len(m['length_bias_checks'])} pairs biased[/red]"
        if biased_pairs else
        f"[green]0/{len(m['length_bias_checks'])} pairs biased[/green]"
    )
    table.add_row("Length-bias check", bias_status)

    console.print(table)


def show_access_certification():
    """Access certification report: who requested which MCP tools, how
    often, and whether it was granted or denied - the IGA "certification"
    concept applied to the agent's own tool privileges. See
    governance/policy.py for the underlying birthright/elevated access
    model this reports on."""
    try:
        from governance.policy import certification_report
    except ImportError:
        console.print("[dim]governance module not available.[/dim]")
        return

    report = certification_report()
    breakdown = report["breakdown"]
    if not breakdown:
        console.print("[dim]No access log entries yet - run a session first.[/dim]")
        return

    table = Table(
        title="Access certification (all sessions) - MCP tool grants/denials",
        box=box.ROUNDED,
    )
    table.add_column("Tool")
    table.add_column("Requesting node")
    table.add_column("Decision")
    table.add_column("Count", justify="right")
    for row in breakdown:
        decision_style = "green" if row["decision"] == "GRANTED" else "red"
        table.add_row(
            row["tool"], row["node"],
            f"[{decision_style}]{row['decision']}[/{decision_style}]",
            str(row["count"]),
        )
    console.print(table)

    denied = [r for r in breakdown if r["decision"] == "DENIED"]
    if denied:
        console.print(
            f"[dim]{sum(r['count'] for r in denied)} total denial(s) across "
            f"{len(denied)} tool/node combination(s) - denials are expected "
            f"once a session's elevated-access limit is reached, not "
            f"necessarily an error.[/dim]"
        )


def main():
    console.print(Panel.fit(
        "Placement Prep Agent — Evaluation Dashboard",
        border_style="cyan",
    ))
    console.print()
    show_topic_breakdown()
    console.print()
    show_recent_turns()
    console.print()
    show_gateway_costs()
    console.print()
    show_judge_calibration()
    console.print()
    show_access_certification()


if __name__ == "__main__":
    main()
