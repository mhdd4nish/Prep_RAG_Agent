"""
Single source of truth for the judge LLM's prompt and response parsing.

Both the live graph (agents/nodes.py: evaluate_answer) and the calibration
harness (evaluation/calibration.py) import score_answer() from here. This
matters specifically for calibration: if the live node built its own prompt
separately from the calibration script, you could "validate" a judge that
isn't the one actually scoring real sessions. Keeping one implementation
guarantees the calibration report describes the judge that is really in use.
"""

from langchain.prompts import ChatPromptTemplate

JUDGE_SYSTEM_PROMPT = (
    "You are a strict technical interview evaluator. You will be given: "
    "the interview question, reference context from documents, and the "
    "candidate's answer.\n\n"
    "Score the answer from 1 to 10 based on three things, in this order of "
    "importance: (1) ACCURACY - is every claim actually correct against "
    "the reference context, (2) COMPLETENESS - does it address every part "
    "of what was asked, including the underlying mechanism, not just the "
    "label or term, (3) CLARITY - is it easy to follow.\n\n"
    "Score strictly against these anchors - do not default to the middle "
    "of the range:\n"
    "9-10: Technically accurate, addresses every part of the question, "
    "explains the actual mechanism (not just names it), correct "
    "terminology throughout.\n"
    "7-8: Accurate and addresses the question, but missing one dimension "
    "of depth (e.g. names the right concept without explaining how/why it "
    "works, or only partially covers a multi-part question).\n"
    "5-6: Directionally correct but shallow - a correct surface claim with "
    "no supporting mechanism, or only partially answers a multi-part "
    "question.\n"
    "3-4: Mostly vague, largely restates the question back without new "
    "information, or contains a partial inaccuracy.\n"
    "1-2: No real technical content, factually wrong, or a non-answer.\n\n"
    "Two specific failure modes to actively guard against, because they "
    "are easy to fall for:\n"
    "- LENGTH AND CONFIDENCE ARE NOT SUBSTANCE. A long, fluent, "
    "professional-sounding answer that never actually states the specific "
    "mechanism, fact, or distinction the question asked for must be scored "
    "LOW (3-4 range), regardless of how polished or confident it reads. "
    "Judge only the concrete technical claims present - reward density of "
    "correct, relevant content, not word count or tone.\n"
    "- CHECK COMPLETENESS EXPLICITLY. If the question has multiple parts "
    "(e.g. 'what is X and how do you do Y'), verify each part was actually "
    "answered before scoring - do not let a strong answer to one part "
    "compensate for silence on another.\n\n"
    "If the candidate's answer includes a block labeled '[VERIFIED CODE "
    "EXECUTION RESULT]', that block is ground truth from actually running "
    "the code - not the candidate's claim, and not something you should "
    "guess about. Your feedback must accurately reflect what that block "
    "actually says. Do NOT invent an alternative explanation (e.g. do not "
    "say 'likely an infinite loop' unless the block explicitly says it "
    "timed out) - if it names a specific error, quote or accurately "
    "paraphrase that error, don't substitute a different guess. If the "
    "error is clearly about a missing import or missing package (e.g. "
    "NameError for an undefined class, ModuleNotFoundError) rather than "
    "incorrect logic, say so explicitly, and weigh that less heavily than "
    "a genuine logic error - the code's design may still be correct even "
    "if this specific sandbox couldn't run it.\n\n"
    "Respond in this EXACT format:\n"
    "SCORE: <number>\n"
    "FEEDBACK: <2-3 sentences explaining what was good and what was missing>\n"
    "Do not add anything else."
)

_PROMPT = ChatPromptTemplate.from_messages([
    ("system", JUDGE_SYSTEM_PROMPT),
    ("human", (
        "Question : {question}\n\n"
        "Reference context:\n{context}\n\n"
        "Candidate's answer:\n{answer}"
    ))
])


def parse_judge_response(raw: str) -> tuple[int, str]:
    """Parses the judge's SCORE/FEEDBACK response. Falls back to a neutral
    score of 5 with the raw text as feedback if the model doesn't follow
    the format (matches the original evaluate_answer behaviour)."""
    score, feedback = 5, raw
    for line in raw.splitlines():
        if line.startswith("SCORE:"):
            try:
                score = int(line.split(":")[1].strip())
            except ValueError:
                pass
        if line.startswith("FEEDBACK:"):
            feedback = line.split(":", 1)[1].strip()
    return score, feedback


def build_execution_grounded_answer(candidate_answer: str, exec_result: dict) -> str:
    """Appends a clearly-labeled, ground-truth execution result to a
    candidate's answer, so the judge can distinguish what the candidate
    claimed from what actually happened when their code ran. Single
    source of truth used by both the live agent (agents/nodes.py:
    evaluate_answer) and the calibration harness's grounding checks
    (evaluation/calibration.py) - keeping them identical means calibration
    tests the exact formatting the judge really sees, not a re-typed
    approximation of it."""
    if exec_result.get("timed_out"):
        exec_summary = "TIMED OUT (exceeded execution time limit - likely an infinite loop or unbounded recursion)."
    elif exec_result.get("success"):
        stdout = exec_result.get("stdout", "").strip() or "(no output)"
        exec_summary = f"Ran successfully. Actual stdout: {stdout}"
    else:
        stderr = exec_result.get("stderr", "").strip() or "(no error message captured)"
        exec_summary = f"Raised an error when actually run. Actual stderr: {stderr}"

    return (
        f"{candidate_answer}\n\n"
        f"[VERIFIED CODE EXECUTION RESULT - not written by the "
        f"candidate, this is ground truth from actually running their "
        f"code]: {exec_summary}"
    )


def score_answer(llm, question: str, context: str, answer: str) -> tuple[int, str]:
    """Sends one question/context/answer triple to the judge LLM and returns
    (score, feedback). This is the exact call path used in production."""
    chain = _PROMPT | llm
    result = chain.invoke({
        "question": question,
        "context": context,
        "answer": answer,
    }).content.strip()
    return parse_judge_response(result)
