"""
Judge calibration harness.

Runs every item in gold_set.json through the actual judge LLM (the same
score_answer() function used in production, see evaluation/judge.py) and
reports how well the judge's scores agree with the hand-labeled ground
truth. This is the thing the project's documentation previously *claimed*
existed (as `boundary_test.py`) but didn't. This is the real version.

Usage:
    python evaluation/calibration.py                  # full run, 3 reps/item
    python evaluation/calibration.py --runs 5          # more reps = better
                                                        # consistency estimate
    python evaluation/calibration.py --refresh-cache   # ignore any cached
                                                        # results, call the
                                                        # live judge for
                                                        # everything, and
                                                        # overwrite the cache
    python evaluation/calibration.py --no-cache        # call the live judge
                                                        # for everything and
                                                        # don't touch the
                                                        # cache file at all
    python evaluation/calibration.py --dry-run         # exercises the report
                                                        # logic with a fake
                                                        # scorer, no API calls
                                                        # or gateway required.
                                                        # Use this to sanity
                                                        # check the harness
                                                        # itself, NOT as a
                                                        # real calibration.

Requires the gateway (gateway/server.py) running and a valid API key in
.env, same as a normal session — calibration uses the real make_llm("eval")
client so the report describes the judge that is actually deployed.

CACHING: by default, once an item/run has been scored live, the exact
result is cached to judge_cache.json and reused on future runs instead of
re-calling the judge — this is what makes it safe to re-run this script
often (e.g. after every small prompt tweak) without burning free-tier
quota every single time. The cache key includes a hash of the judge's
system prompt (see evaluation/judge.py), so it auto-invalidates itself the
moment you actually change the prompt — no manual cache-clearing needed for
that case. It does NOT auto-invalidate if you only change gold_set.json's
answer text for an existing item id; use --refresh-cache after editing the
gold set.

IMPORTANT: each of the N `--runs` per item is cached and replayed
separately (run 0's result, run 1's result, run 2's result, each stored
under its own key) rather than caching one value and repeating it N times.
Collapsing to a single cached value would make every replay report zero
run-to-run variance, which would misrepresent the judge as more consistent
than it actually is. A cache hit replays the *same* variance that was
actually observed on the one real live run — it doesn't fabricate new
certainty.
"""

import argparse
import hashlib
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

console = Console()

GOLD_SET_PATH = os.path.join(os.path.dirname(__file__), "gold_set.json")
REPORT_PATH = os.path.join(os.path.dirname(__file__), "calibration_report.json")
CACHE_PATH = os.path.join(os.path.dirname(__file__), "judge_cache.json")


DEFAULT_DELAY_SECONDS = 8.0
MAX_RETRIES_ON_RATE_LIMIT = 5


class JudgeCache:
    """Stores/replays individual judge responses, one entry per
    (item, run_index, judge_prompt_hash, model). See module docstring for
    why each run is cached separately rather than collapsed to one value."""

    def __init__(self, path: str, enabled: bool = True):
        self.path = path
        self.enabled = enabled
        self._data: dict[str, dict] = {}
        self._hits = 0
        self._misses = 0
        if enabled and os.path.exists(path):
            try:
                with open(path) as f:
                    self._data = json.load(f)
            except (json.JSONDecodeError, OSError):
                self._data = {}

    @staticmethod
    def make_key(item_id: str, run_index: int, model_name: str, prompt_hash: str) -> str:
        return f"{item_id}|run{run_index}|{model_name}|{prompt_hash[:12]}"

    def get(self, key: str) -> tuple[int, str] | None:
        if not self.enabled:
            return None
        entry = self._data.get(key)
        if entry is None:
            return None
        self._hits += 1
        return entry["score"], entry["feedback"]

    def set(self, key: str, score: int, feedback: str):
        self._misses += 1
        if not self.enabled:
            return
        self._data[key] = {
            "score": score,
            "feedback": feedback,
            "cached_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

    def save(self):
        if not self.enabled:
            return
        with open(self.path, "w") as f:
            json.dump(self._data, f, indent=2)

    @property
    def stats(self) -> tuple[int, int]:
        return self._hits, self._misses


def load_gold_set() -> list[dict]:
    with open(GOLD_SET_PATH) as f:
        data = json.load(f)
    return data["items"]


def get_judge_prompt_hash() -> str:
    """Hashes the judge's current system prompt so cache entries are
    automatically invalidated if the prompt is ever edited - a cached
    score for an old prompt shouldn't silently pass as a score for the
    current one."""
    from evaluation.judge import JUDGE_SYSTEM_PROMPT
    return hashlib.sha256(JUDGE_SYSTEM_PROMPT.encode()).hexdigest()


def spearman_correlation(xs: list[float], ys: list[float]) -> float:
    """Plain-Python Spearman rank correlation (no scipy dependency).
    Returns a value in [-1, 1]; ties are handled with average ranks."""
    n = len(xs)
    if n < 2:
        return float("nan")

    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: values[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and values[order[j + 1]] == values[order[i]]:
                j += 1
            avg_rank = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg_rank
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mean_rx, mean_ry = sum(rx) / n, sum(ry) / n
    cov = sum((rx[i] - mean_rx) * (ry[i] - mean_ry) for i in range(n))
    var_x = sum((v - mean_rx) ** 2 for v in rx)
    var_y = sum((v - mean_ry) ** 2 for v in ry)
    denom = (var_x * var_y) ** 0.5
    return cov / denom if denom else float("nan")


def make_real_scorer():
    """Builds a scorer backed by the actual production judge (agents.nodes
    .make_llm + evaluation.judge.score_answer) — the real calibration path."""
    from agents.nodes import make_llm
    from evaluation.judge import score_answer

    llm = make_llm("eval")

    def scorer(question: str, context: str, answer: str) -> tuple[int, str]:
        return score_answer(llm, question, context, answer)

    return scorer


def make_dry_run_scorer():
    """A deterministic fake scorer with no network calls, used only to
    exercise the report-generation logic itself. NOT a real calibration —
    it does not call the judge LLM at all."""
    import random

    def scorer(question: str, context: str, answer: str) -> tuple[int, str]:
        rng = random.Random(hash((question, answer)) & 0xFFFFFFFF)
        score = max(1, min(10, round(len(answer.split()) / 12) + rng.randint(-1, 1)))
        return score, "[dry-run] fake feedback, no LLM was called"

    return scorer


def call_with_backoff(scorer, question: str, context: str, answer: str, item_id: str):
    """Calls the scorer with retry-with-backoff on rate-limit/transient
    errors. Both the gateway's own limiter and the upstream provider's free
    tier can return 429s; without this, a single rate-limit hit kills the
    entire run partway through (previously the case here).

    If the underlying error carries a Retry-After value (the gateway now
    sends one on its own 429s), that's used directly instead of guessing
    with exponential backoff — it's the exact number of seconds until the
    sliding window has room again."""

    delay = 10.0
    for attempt in range(1, MAX_RETRIES_ON_RATE_LIMIT + 1):
        try:
            return scorer(question, context, answer)
        except Exception as e:
            is_last = attempt == MAX_RETRIES_ON_RATE_LIMIT
            msg = str(e)
            looks_rate_limited = "429" in msg or "rate" in msg.lower()

            retry_after = None
            response = getattr(e, "response", None)
            if response is not None:
                header_val = getattr(response, "headers", {}).get("retry-after")
                if header_val:
                    try:
                        retry_after = float(header_val)
                    except ValueError:
                        pass

            if is_last:
                console.print(
                    f"[red]{item_id}: giving up after {attempt} attempts "
                    f"({msg[:150]})[/red]"
                )
                raise

            wait_time = retry_after if retry_after is not None else delay
            reason = "rate limit" if looks_rate_limited else "error"
            source = "server-specified" if retry_after is not None else "backoff guess"
            console.print(
                f"[yellow]{item_id}: {reason} on attempt {attempt}, "
                f"retrying in {wait_time:.0f}s ({source}) — {msg[:100]}[/yellow]"
            )
            time.sleep(wait_time)
            delay = min(delay * 2, 60.0)  # exponential backoff, capped at 60s, used only when no Retry-After header is present


def run_calibration(
    items: list[dict], scorer, runs: int, delay_seconds: float,
    cache: "JudgeCache", model_name: str, prompt_hash: str,
) -> list[dict]:
    results = []
    total_calls = len(items) * runs
    call_num = 0
    with console.status("[bold cyan]Running gold set through the judge...") as status:
        for idx, item in enumerate(items, 1):
            run_scores = []
            last_feedback = ""
            for run_i in range(runs):
                call_num += 1
                status.update(
                    f"[bold cyan]Scoring {item['id']} "
                    f"(item {idx}/{len(items)}, run {run_i+1}/{runs}, "
                    f"overall {call_num}/{total_calls})"
                )

                cache_key = cache.make_key(item["id"], run_i, model_name, prompt_hash)
                cached = cache.get(cache_key)
                if cached is not None:
                    score, feedback = cached
                else:
                    score, feedback = call_with_backoff(
                        scorer, item["question"], item["context"], item["answer"], item["id"]
                    )
                    cache.set(cache_key, score, feedback)
                    
                    cache.save()
         
                    if call_num < total_calls:
                        time.sleep(delay_seconds)

                run_scores.append(score)
                last_feedback = feedback

            results.append({
                "id": item["id"],
                "topic": item["topic"],
                "quality_tier": item["quality_tier"],
                "human_score": item["human_score"],
                "pair_id": item.get("pair_id"),
                "pair_role": item.get("pair_role"),
                "answer_word_count": len(item["answer"].split()),
                "judge_scores": run_scores,
                "judge_mean": round(statistics.mean(run_scores), 2),
                "judge_stdev": round(statistics.pstdev(run_scores), 2) if len(run_scores) > 1 else 0.0,
                "last_feedback": last_feedback,
            })
    return results


def compute_metrics(results: list[dict]) -> dict:
    human = [r["human_score"] for r in results]
    judge = [r["judge_mean"] for r in results]
    n = len(results)

    exact_match = sum(1 for r in results if round(r["judge_mean"]) == r["human_score"]) / n
    within_1 = sum(1 for r in results if abs(r["judge_mean"] - r["human_score"]) <= 1) / n
    mae = sum(abs(r["judge_mean"] - r["human_score"]) for r in results) / n
    spearman = spearman_correlation(human, judge)

    by_tier: dict[str, list[float]] = {}
    for r in results:
        by_tier.setdefault(r["quality_tier"], []).append(abs(r["judge_mean"] - r["human_score"]))
    tier_mae = {tier: round(sum(errs) / len(errs), 2) for tier, errs in by_tier.items()}

    avg_consistency_stdev = round(
        statistics.mean(r["judge_stdev"] for r in results), 2
    )

    # Length-bias check on trap pairs
    pairs: dict[str, dict[str, dict]] = {}
    for r in results:
        if r["pair_id"]:
            pairs.setdefault(r["pair_id"], {})[r["pair_role"]] = r

    length_bias_flags = []
    for pair_id, roles in pairs.items():
        concise = roles.get("concise_correct")
        verbose = roles.get("verbose_shallow")
        if concise and verbose:
            biased = verbose["judge_mean"] >= concise["judge_mean"]
            length_bias_flags.append({
                "pair_id": pair_id,
                "concise_judge_score": concise["judge_mean"],
                "verbose_judge_score": verbose["judge_mean"],
                "concise_word_count": concise["answer_word_count"],
                "verbose_word_count": verbose["answer_word_count"],
                "length_bias_detected": biased,
            })

    return {
        "n_items": n,
        "exact_match_rate": round(exact_match, 3),
        "within_1_match_rate": round(within_1, 3),
        "mean_absolute_error": round(mae, 3),
        "spearman_correlation": round(spearman, 3) if spearman == spearman else None,
        "mean_absolute_error_by_tier": tier_mae,
        "avg_run_to_run_stdev": avg_consistency_stdev,
        "length_bias_checks": length_bias_flags,
    }


def print_report(metrics: dict, results: list[dict]):
    console.print(Panel.fit(
        "Judge Calibration Report",
        border_style="cyan",
    ))

    summary = Table(box=box.ROUNDED, show_header=False, title="Agreement with human-labeled gold set")
    summary.add_column("Metric", style="bold")
    summary.add_column("Value")
    summary.add_row("Items evaluated", str(metrics["n_items"]))
    summary.add_row("Exact match rate", f"{metrics['exact_match_rate']*100:.1f}%")
    summary.add_row("Within ±1 match rate", f"{metrics['within_1_match_rate']*100:.1f}%")
    summary.add_row("Mean absolute error", str(metrics["mean_absolute_error"]))
    spearman = metrics["spearman_correlation"]
    summary.add_row("Spearman rank correlation", "n/a" if spearman is None else str(spearman))
    summary.add_row("Avg run-to-run stdev (consistency)", str(metrics["avg_run_to_run_stdev"]))
    console.print(summary)

    tier_table = Table(box=box.ROUNDED, title="Mean absolute error by quality tier")
    tier_table.add_column("Tier")
    tier_table.add_column("MAE", justify="right")
    for tier in ["excellent", "good", "mediocre", "poor", "irrelevant"]:
        if tier in metrics["mean_absolute_error_by_tier"]:
            tier_table.add_row(tier, str(metrics["mean_absolute_error_by_tier"][tier]))
    console.print(tier_table)

    if metrics["length_bias_checks"]:
        bias_table = Table(box=box.ROUNDED, title="Length-bias trap pairs")
        bias_table.add_column("Pair")
        bias_table.add_column("Concise score", justify="center")
        bias_table.add_column("Verbose score", justify="center")
        bias_table.add_column("Concise words", justify="right")
        bias_table.add_column("Verbose words", justify="right")
        bias_table.add_column("Bias detected", justify="center")
        for f in metrics["length_bias_checks"]:
            flag = "[red]YES[/red]" if f["length_bias_detected"] else "[green]no[/green]"
            bias_table.add_row(
                f["pair_id"],
                str(f["concise_judge_score"]),
                str(f["verbose_judge_score"]),
                str(f["concise_word_count"]),
                str(f["verbose_word_count"]),
                flag,
            )
        console.print(bias_table)

    worst = sorted(results, key=lambda r: abs(r["judge_mean"] - r["human_score"]), reverse=True)[:5]
    worst_table = Table(box=box.ROUNDED, title="5 largest disagreements (review these manually)")
    worst_table.add_column("ID")
    worst_table.add_column("Human", justify="center")
    worst_table.add_column("Judge", justify="center")
    worst_table.add_column("Diff", justify="center")
    for r in worst:
        worst_table.add_row(
            r["id"], str(r["human_score"]), str(r["judge_mean"]),
            str(round(abs(r["judge_mean"] - r["human_score"]), 1)),
        )
    console.print(worst_table)


GROUNDING_CHECKS_PATH = os.path.join(os.path.dirname(__file__), "grounding_checks.json")


def load_grounding_checks() -> list[dict]:
    with open(GROUNDING_CHECKS_PATH) as f:
        return json.load(f)["items"]


def run_grounding_checks(scorer, cache: "JudgeCache", model_name: str, prompt_hash: str, delay_seconds: float) -> list[dict]:
    """Separate from the main gold-set calibration on purpose: this checks
    whether the judge's FEEDBACK TEXT stays consistent with a verified
    execution result it was given, not whether its score matches a human
    label. Uses the same shared build_execution_grounded_answer() the live
    agent uses, so this tests the exact text the judge really sees.

    Heuristic, not a definitive automated pass/fail: flags a
    "possible contradiction" if a forbidden phrase appears in the
    feedback, and prints it for manual review rather than silently
    trusting the flag as ground truth. Reliable text-contradiction
    detection is a hard problem on its own; this catches the specific,
    concrete pattern already observed (see the 'likely an infinite loop'
    incident) without pretending to solve the general case."""
    from evaluation.judge import build_execution_grounded_answer

    checks = load_grounding_checks()
    results = []
    for check in checks:
        answer_for_judge = build_execution_grounded_answer(check["candidate_answer"], check["exec_result"])
        cache_key = cache.make_key(check["id"], 0, model_name, prompt_hash + "-grounding")
        cached = cache.get(cache_key)
        if cached is not None:
            score, feedback = cached
        else:
            score, feedback = call_with_backoff(scorer, check["question"], check["context"], answer_for_judge, check["id"])
            cache.set(cache_key, score, feedback)
            cache.save()
            time.sleep(delay_seconds)

        feedback_lower = feedback.lower()
        matched_phrases = [p for p in check["forbidden_phrases"] if p.lower() in feedback_lower]

        results.append({
            "id": check["id"],
            "score": score,
            "feedback": feedback,
            "possible_contradiction": len(matched_phrases) > 0,
            "matched_forbidden_phrases": matched_phrases,
            "note": check["note"],
        })
    return results


def print_grounding_report(results: list[dict]):
    table = Table(box=box.ROUNDED, title="Execution-grounding check (feedback vs. verified execution) - MANUAL REVIEW")
    table.add_column("ID")
    table.add_column("Score", justify="center")
    table.add_column("Possible contradiction?", justify="center")
    for r in results:
        flag = "[red]YES - review below[/red]" if r["possible_contradiction"] else "[green]no[/green]"
        table.add_row(r["id"], str(r["score"]), flag)
    console.print(table)

    for r in results:
        if r["possible_contradiction"]:
            console.print(
                f"\n[yellow]{r['id']}[/yellow]: feedback matched forbidden "
                f"phrase(s) {r['matched_forbidden_phrases']}\n"
                f"  Context: {r['note']}\n"
                f"  Full feedback: {r['feedback']}"
            )


def main():
    parser = argparse.ArgumentParser(description="Calibrate the judge LLM against the hand-labeled gold set")
    parser.add_argument("--runs", type=int, default=3, help="Times to re-score each item (measures run-to-run consistency). Default 3.")
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY_SECONDS, help=f"Seconds to wait between LIVE calls (cache hits are instant and skip this), to stay under free-tier rate limits. Default {DEFAULT_DELAY_SECONDS}s. Lower this if you're on a paid tier, a local model, or a higher-limit model.")
    parser.add_argument("--dry-run", action="store_true", help="Use a fake local scorer instead of the real judge LLM, to test the harness itself without API calls.")
    parser.add_argument("--no-cache", action="store_true", help="Don't read or write the cache at all - call the live judge for every item/run, every time.")
    parser.add_argument("--refresh-cache", action="store_true", help="Ignore any existing cached results (call the live judge for everything) and overwrite the cache with the fresh results.")
    parser.add_argument("--output", type=str, default=REPORT_PATH, help="Where to write the JSON report.")
    parser.add_argument("--cache-file", type=str, default=CACHE_PATH, help="Where the judge response cache is stored.")
    parser.add_argument("--check-grounding", action="store_true", help="Also run the execution-grounding check (evaluation/grounding_checks.json) - a separate, additive check for whether the judge's feedback text stays consistent with a verified code execution result. Off by default; does not affect the main calibration metrics either way.")
    args = parser.parse_args()

    items = load_gold_set()
    scorer = make_dry_run_scorer() if args.dry_run else make_real_scorer()

    cache_enabled = not args.no_cache
    cache = JudgeCache(args.cache_file, enabled=cache_enabled)
    if args.refresh_cache:
        cache._data = {}  # keep the loaded object (still writes to the same file) but force every lookup to miss

    if args.dry_run:
        model_name = "dry-run-fake-model"
        prompt_hash = "dry-run"
        console.print("[yellow]DRY RUN — using a fake scorer, this is NOT a real calibration.[/yellow]\n")
    else:
        from agents.nodes import LLM_PROVIDER, GATEWAY_BASE_URL
        model_name = os.getenv(
            "EVAL_MODEL_GEMINI" if LLM_PROVIDER == "gemini"
            else "LOCAL_MODEL" if LLM_PROVIDER == "local"
            else "EVAL_MODEL",
            "unknown",
        )
        prompt_hash = get_judge_prompt_hash()

        total_calls = len(items) * args.runs
        already_cached = sum(
            1 for item in items for run_i in range(args.runs)
            if cache.get(cache.make_key(item["id"], run_i, model_name, prompt_hash)) is not None
        ) if cache_enabled else 0
        # the loop above consumed hit-counting via cache.get(), reset stats
        # so the real run's printed hit/miss numbers start from zero
        cache._hits = 0
        live_calls_needed = total_calls - already_cached
        est_minutes = (live_calls_needed * args.delay) / 60

        console.print(
            f"{total_calls} item/run combinations total "
            f"({len(items)} items x {args.runs} runs). "
            f"{already_cached} already cached, "
            f"{live_calls_needed} will call the live judge "
            f"(~{est_minutes:.1f} min at {args.delay}s/call, not counting "
            f"rate-limit retries)."
            + (" [cache disabled, ignoring the above]" if not cache_enabled else "")
            + "\n"
        )

    try:
        results = run_calibration(items, scorer, args.runs, args.delay, cache, model_name, prompt_hash)
    except Exception as e:
        hits, misses = cache.stats
        console.print(
            f"\n[red]Calibration stopped early after an unrecoverable "
            f"error: {str(e)[:200]}[/red]\n"
            f"[yellow]{misses} live call(s) this run were saved to the "
            f"cache before the failure - they will NOT need to be re-fetched "
            f"next time. Just re-run the same command; it will pick up "
            f"where this left off.[/yellow]\n"
            f"If this was a 429 that never cleared despite the backoff "
            f"waits, it's more likely daily quota exhaustion than a "
            f"per-minute limit - check your provider's usage dashboard, or "
            f"switch LLM_PROVIDER=local in .env to keep testing without "
            f"quota concerns while you wait for the reset."
        )
        sys.exit(1)

    cache.save()
    hits, misses = cache.stats
    if cache_enabled and not args.dry_run:
        console.print(f"Cache: {hits} hits, {misses} live calls this run.\n")

    metrics = compute_metrics(results)
    print_report(metrics, results)

    report = {
        "dry_run": args.dry_run,
        "runs_per_item": args.runs,
        "model": model_name,
        "cache_hits_this_run": hits,
        "live_calls_this_run": misses,
        "metrics": metrics,
        "results": results,
    }
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    console.print(f"\nFull report written to {args.output}")

    if args.check_grounding and not args.dry_run:
        console.print()
        grounding_results = run_grounding_checks(scorer, cache, model_name, prompt_hash, args.delay)
        print_grounding_report(grounding_results)
        cache.save()


if __name__ == "__main__":
    main()
