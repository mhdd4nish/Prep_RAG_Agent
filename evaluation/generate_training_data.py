"""
Generates a synthetic training set for LoRA-distilling the judge LLM into
a small local model.

WHAT THIS IS: distillation data, not new "ground truth." Every score in
the output comes from the same score_answer() function (evaluation/judge.py)
that grades real sessions - here it's playing "teacher," not final judge.
The 27-item evaluation/gold_set.json is NOT touched here and stays reserved
for calibrating the fine-tuned model afterward (evaluation/calibration.py) -
if you train and evaluate on the same data you learn nothing about
generalization.

WHY SYNTHETIC AND SCORE-TIERED, NOT JUST SAMPLED FROM LOGS: real session
answers skew high (candidates mostly attempt a real answer), which would
teach a distilled model to always guess 7-9. Each generated question gets
explicit answers requested at each of the five score bands from
evaluation/RUBRIC.md (9-10, 7-8, 5-6, 3-4, 1-2), so the model actually sees
what a bad answer looks like, not just good ones with noise.

REUSE, NOT DUPLICATION: question generation calls agents.nodes.generate_question
(the exact function retrieve_question() calls live) and grading calls
evaluation.judge.score_answer (the exact function evaluate_answer() calls
live). If either prompt changes, this script's output changes with it
automatically - there's no second copy of either prompt to drift out of
sync.

Usage:
    python evaluation/generate_training_data.py                  # full run
    python evaluation/generate_training_data.py --per-topic 20    # fewer/topic
    python evaluation/generate_training_data.py --dry-run         # exercises
                                                                    # the pipeline
                                                                    # with a fake
                                                                    # LLM, no API
                                                                    # calls or
                                                                    # gateway
                                                                    # required
    python evaluation/generate_training_data.py --resume          # skip topics
                                                                    # already
                                                                    # written to
                                                                    # the output
                                                                    # file

Requires the gateway running and LLM_PROVIDER set (same as a normal
session) unless --dry-run is used.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, MofNCompleteColumn

console = Console()

OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "training_data.jsonl")

# Score bands directly from evaluation/RUBRIC.md - kept in sync manually
# since the rubric is markdown, not importable. If RUBRIC.md's bands
# change, update this dict to match.
SCORE_BANDS = {
    "excellent": (9, 10, "Technically accurate, addresses every part of the "
                          "question, explains the actual mechanism (not just "
                          "names it), correct terminology throughout."),
    "good": (7, 8, "Accurate and addresses the question, but missing one "
                   "dimension of depth - names the right concept without "
                   "explaining how/why it works, or only partially covers "
                   "a multi-part question."),
    "mediocre": (5, 6, "Directionally correct but shallow - a correct "
                       "surface claim with no supporting mechanism, or "
                       "only partially answers a multi-part question."),
    "poor": (3, 4, "Mostly vague, largely restates the question back "
                   "without new information, or contains a partial "
                   "inaccuracy."),
    "wrong": (1, 2, "No real technical content, factually wrong, or a "
                    "non-answer."),
}

# Mirrors main.py's DEFAULT_TOPICS - kept as a separate constant (not
# imported from main.py) so this script has no dependency on main.py's
# CLI-argument-parsing code, only on the topic strings themselves.
TOPICS = [
    "RAG and vector databases",
    "LangChain and LangGraph",
    "overfitting and regularisation",
    "transformer architecture",
    "system design basics",
    "Python OOP",
    "time complexity and Big O",
    "SQL queries",
]


def build_answer_generation_prompt(question: str, context: str, tier: str) -> list[tuple[str, str]]:
    """Prompts an LLM to write ONE answer deliberately targeting a specific
    score band, so the training set has real spread across the rubric
    instead of skewing toward good-faith answers."""
    lo, hi, description = SCORE_BANDS[tier]
    return [
        ("system", (
            "You are generating training data for a technical interview "
            "judge model. Write ONE candidate answer to the given "
            f"question that would deserve a score of {lo}-{hi} out of 10 "
            f"under this standard: {description}\n\n"
            "The answer must sound like a real candidate wrote it, not "
            "like you are labeling an example - no meta-commentary, no "
            "'this is a poor answer because...'. Just write the answer "
            "itself, in the voice of the candidate.\n\n"
            "Output only the answer text, nothing else."
        )),
        ("human", f"Question: {question}\n\nReference context:\n{context}"),
    ]


def generate_dataset(per_topic: int, dry_run: bool, resume: bool):
    from langchain.prompts import ChatPromptTemplate
    from agents.nodes import get_retriever, make_llm, generate_question
    from evaluation.judge import score_answer

    if dry_run:
        from langchain_core.runnables import Runnable

        class _FakeLLM(Runnable):
            """Deterministic stand-in so the pipeline can be sanity-checked
            without a gateway, API key, or network access - mirrors
            calibration.py's own --dry-run pattern. Must subclass Runnable,
            not just duck-type .invoke(): generate_question() (agents/
            nodes.py) and build_answer_generation_prompt()'s chain both
            build `prompt | llm`, and langchain_core's `|` operator
            type-checks its right-hand side against Runnable explicitly -
            a plain object with an invoke() method is rejected before
              invoke() is ever called."""
            def invoke(self, _inputs, config=None, **kwargs):
                class _R:
                    content = "What is the time complexity of binary search?"
                return _R()

        class _FakeRetriever:
            def get_relevant_documents(self, query):
                class _Doc:
                    page_content = "Binary search halves the search space each step, giving O(log n) time on a sorted array."
                return [_Doc()]

        retriever, llm = _FakeRetriever(), _FakeLLM()

        def fake_score_answer(llm, question, context, answer):
            return 7, "Dry-run placeholder score - not a real judge call."

        _score_answer = fake_score_answer
    else:
        retriever = get_retriever()
        llm = make_llm("eval")
        _score_answer = score_answer

    # Resume is keyed on (topic, q_idx) - a stable position - not on the
    # generated question's text. generate_question() calls a live LLM, so
    # re-running it for "the same" question can produce different text
    # (no temperature=0, and retrieval itself isn't guaranteed identical
    # either); keying dedup on text meant a resumed run silently
    # regenerated and re-wrote everything instead of skipping it, which
    # defeats the entire point of --resume (not re-spending API quota on
    # work already done). Counting existing rows per topic and resuming
    # from the next un-covered q_idx avoids that.
    done_per_topic = {}
    max_q_idx_seen = {}
    mode = "a"
    if resume and os.path.exists(OUTPUT_PATH):
        with open(OUTPUT_PATH) as f:
            for line in f:
                row = json.loads(line)
                max_q_idx_seen[row["topic"]] = max(
                    max_q_idx_seen.get(row["topic"], -1), row["q_idx"]
                )
        # +1 applied exactly once per topic, after seeing every row -
        # NOT inside the loop above, which would compound it once per
        # row (5 tier-rows sharing one q_idx would otherwise push the
        # count to 5x too high).
        done_per_topic = {topic: max_q + 1 for topic, max_q in max_q_idx_seen.items()}
        console.print(
            f"[yellow]Resuming - {sum(done_per_topic.values())} question-slots "
            f"already covered across {len(done_per_topic)} topics.[/yellow]"
        )
    else:
        mode = "w"

    total = len(TOPICS) * per_topic * len(SCORE_BANDS)
    written = 0

    with open(OUTPUT_PATH, mode) as out_f, Progress(
        SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
        BarColumn(), MofNCompleteColumn(), console=console,
    ) as progress:
        task = progress.add_task("Generating training data", total=total)

        for topic in TOPICS:
            already_done = done_per_topic.get(topic, 0)
            if already_done > 0:
                progress.advance(task, already_done * len(SCORE_BANDS))

            for q_idx in range(already_done, per_topic):
                result = generate_question(topic, retriever, llm)
                question, context = result["question"], result["context"]

                for tier in SCORE_BANDS:
                    if dry_run:
                        answer = f"[dry-run placeholder answer for tier={tier}]"
                    else:
                        prompt = ChatPromptTemplate.from_messages(
                            build_answer_generation_prompt(question, context, tier)
                        )
                        answer = (prompt | llm).invoke({}).content.strip()

                    score, feedback = _score_answer(llm, question, context, answer)

                    row = {
                        "topic": topic,
                        "q_idx": q_idx,
                        "question": question,
                        "context": context,
                        "tier": tier,
                        "answer": answer,
                        "teacher_score": score,
                        "teacher_feedback": feedback,
                    }
                    out_f.write(json.dumps(row) + "\n")
                    out_f.flush()
                    written += 1
                    progress.advance(task)

                    if not dry_run:
                        time.sleep(1.0)  # stay well under free-tier rate limits

    console.print(f"[green]Wrote {written} new rows to {OUTPUT_PATH}[/green]")


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic training data for judge distillation"
    )
    parser.add_argument("--per-topic", type=int, default=15,
                         help="Questions generated per topic (default 15 -> "
                              "15 * 8 topics * 5 tiers = 600 rows)")
    parser.add_argument("--dry-run", action="store_true",
                         help="Exercise the pipeline with a fake LLM, no "
                              "API calls or gateway required")
    parser.add_argument("--resume", action="store_true",
                         help="Skip (topic, question, tier) rows already "
                              "in the output file instead of overwriting it")
    args = parser.parse_args()

    if not args.resume and os.path.exists(OUTPUT_PATH) and not args.dry_run:
        console.print(
            f"[red]{OUTPUT_PATH} already exists. Use --resume to add to "
            f"it, or delete it first if you want a clean run.[/red]"
        )
        sys.exit(1)

    generate_dataset(per_topic=args.per_topic, dry_run=args.dry_run, resume=args.resume)


if __name__ == "__main__":
    main()
