import os
import re
import uuid
import asyncio
from datetime import datetime

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from agents.state import AgentState
from utils.retriever import HybridRetriever
from guardrails.checker import check_input
from evaluation.logger import log_turn
from evaluation.judge import score_answer, build_execution_grounded_answer
from mcp_client.client import execute_candidate_code as mcp_execute_code
from mcp_client.web_search_client import search_web as mcp_search_web
from governance.policy import check_access

load_dotenv()
console = Console()

PASS_THRESHOLD = int(os.getenv("PASS_THRESHOLD", 7))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", 3))
GATEWAY_BASE_URL = os.getenv("GATEWAY_BASE_URL", "http://localhost:8000")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")

_retriever: HybridRetriever | None = None

def get_retriever() -> HybridRetriever:
    """Lazily builds the HybridRetriever once per process instead of once per
    turn. Loading the embedding model and FAISS/BM25 indexes from disk is the
    most expensive part of retrieve_question, so this avoids paying that cost
    on every question generated in the session."""
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever

def make_llm(model_type: str = "eval") -> ChatOpenAI:
    """Returns a ChatOpenAI instance pointed at the gateway.

    max_retries=0: the OpenAI SDK retries transient errors (like Gemini's
    503s) internally by default, which is invisible to the gateway's own
    rate limiter — check_rate_limit() counts every attempt, including
    hidden SDK-level retries, so a single logical call can silently burn
    2-3 slots out of the local rate-limit budget. Disabling SDK retries
    means one logical call = one gateway call, and retry/backoff is handled
    explicitly instead (see evaluation/calibration.py: call_with_backoff,
    and main.py's own error handling for live sessions).
    """
    if LLM_PROVIDER == "local":
        # Ollama running locally - no rate limits, no quota, no cost, but
        # slower and only as good as whatever model you've pulled. Good for
        # heavy iteration (e.g. calibration runs) without burning cloud
        # quota; swap back to LLM_PROVIDER=gemini for real session quality.
        model_name = os.getenv("LOCAL_MODEL", "local:llama3.1:8b")
        if not model_name.startswith("local:"):
            model_name = f"local:{model_name}"

        return ChatOpenAI(
            model=model_name,
            base_url=f"{GATEWAY_BASE_URL}/local/v1",
            api_key="not-used",
            temperature=0.3,
            max_retries=0,
            request_timeout=180,  # local CPU inference can be slow
        )

    if LLM_PROVIDER == "groq":
        # Groq's free tier: no card required, ~30 RPM/model, fast LPU
        # inference. Same model used for both eval and router by default -
        # Groq's per-model daily cap makes splitting across two different
        # models attractive too, but keeping one model simplifies reasoning
        # about calibration (one judge, not two to separately validate).
        model_name = os.getenv("EVAL_MODEL_GROQ", "llama-3.3-70b-versatile") if model_type == "eval" \
            else os.getenv("ROUTER_MODEL_GROQ", "llama-3.3-70b-versatile")

        return ChatOpenAI(
            model=model_name,
            base_url=f"{GATEWAY_BASE_URL}/groq/v1",
            api_key="not-used",
            temperature=0.3,
            max_retries=0,
        )

    if LLM_PROVIDER == "gemini":
        model_name= os.getenv("EVAL_MODEL_GEMINI", "gemini-3.1-flash-lite") if model_type=="eval" else os.getenv("ROUTER_MODEL_GEMINI", "gemini-2.5-flash")

        return ChatOpenAI(
            model = model_name,
            base_url = f"{GATEWAY_BASE_URL}/gemini/v1",
            api_key="not-used",
            temperature = 0.3,
            max_retries=0,
        )

    model_name = os.getenv("EVAL_MODEL", "gpt-4o-mini") if model_type == "eval" \
        else os.getenv("ROUTER_MODEL", "gpt-4o-mini")

    return ChatOpenAI(
        model=model_name,
        base_url=f"{GATEWAY_BASE_URL}/v1",
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0.3,
        max_retries=0,
    )

def generate_question(topic: str, retriever: HybridRetriever, llm: ChatOpenAI) -> dict:
    """Retrieves context for a topic and generates one interview question
    from it. Pulled out of retrieve_question() so this exact logic can be
    reused by evaluation/generate_training_data.py (synthetic data for
    judge distillation) without duplicating - and risking drift from -
    the prompt actually used in live sessions.

    Returns {"question": str, "context": str, "question_expects_code": bool|None}.
    """
    context_docs = retriever.get_relevant_documents(
        query=f"interview questions about {topic} for fresher positions in software / ML / AI engineer (whichever one is most suited)"
    )
    context = "\n\n".join([doc.page_content for doc in context_docs])

    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are a technical interview coach preparing a fresher engineer "
            "for campus placements at Indian tech companies. "
            "Using ONLY the context provided, generate ONE clear interview question "
            "on the given topic. Make it practical, not just definitional. "
            "Output only the question — no preamble, no numbering.\n\n"
            "Then, on a decision separate from the question itself: would "
            "correctly answering this question require the candidate to "
            "actually WRITE RUNNABLE CODE (a function, class, SQL query, "
            "etc.) as the core of their answer - not just explain an "
            "approach or describe an architecture in prose? If yes, end "
            "your output with the exact literal tag [CODE_EXPECTED] on its "
            "own new line after the question. If the question is "
            "conceptual/architectural and a prose explanation is the "
            "expected answer (even if the explanation might mention code "
            "or a technique by name), do NOT add this tag at all."
        )),
        ("human", f"Topic: {topic}\n\nContext from documents:\n{context}")
    ])
    chain = prompt | llm
    raw_output = chain.invoke({"topic": topic, "context": context}).content.strip()

    # Parse and strip the tag - it's a generation-time signal for the
    # graph's own routing logic, not something the candidate should see.
    question_expects_code = None
    if raw_output.rstrip().endswith("[CODE_EXPECTED]"):
        question_expects_code = True
        question = raw_output.rstrip()[: -len("[CODE_EXPECTED]")].rstrip()
    else:
        question = raw_output

    return {
        "question": question,
        "context": context,
        "question_expects_code": question_expects_code,
    }


def retrieve_question(state: AgentState) -> dict:
    """Picks next topic from remaining topics, queries the hybrid retriever
    (FAISS + BM25), and generates a question from the retrieved context. """

    if not state["topics_remaining"]:
        return {"next_action":"end"}
    
    topic = state["topics_remaining"][0]
    console.print(f"\nTopics: {topic}")

    check_access(state["session_id"], "retrieval", "retrieve_question")  # birthright, always granted - logged for a complete audit trail

    retriever = get_retriever()
    llm = make_llm("eval")
    result = generate_question(topic, retriever, llm)
    question = result["question"]

    console.print(Panel(question, title="Question", border_style="cyan"))

    return {
        "topic" : topic,
        "question": question,
        "retrieved_context": result["context"],
        "retry_count": state.get("retry_count", 0),
        "question_expects_code": result["question_expects_code"],
    }


def read_multiline_answer() -> str:
    """Reads the candidate's answer across multiple real lines, not one
    flattened terminal line. Terminated by a line containing only END
    (case-insensitive) so blank lines within the answer (common in real
    code, and in multi-paragraph prose) don't accidentally end input.

    This replaces a single Prompt.ask() call, which could only ever
    capture one physical line - fine for short answers, but genuinely
    unable to express certain valid multi-statement Python (e.g. two
    separate class definitions can't be joined with a semicolon on one
    line; that's a hard SyntaxError, not a style choice) or naturally
    multi-paragraph design explanations."""
    console.print(
        "\n[bold]Your answer[/bold] "
        "[dim](type your answer across as many lines as you like, then a "
        "line containing only END to submit)[/dim]"
    )
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip().upper() == "END":
            break
        lines.append(line)
    return "\n".join(lines)


def check_guardrail(state: AgentState) -> dict:
    """
    Gets user's answer, then runs it through the guardrail checker. 
    Blocks prompt injections and obvious misuse before anything reacher main llm"""

    raw = read_multiline_answer()
    status, reason = check_input(raw)

    if status == "BLOCKED":
        console.print(f"Input Blocked: {reason}\n"
                      "Please answer the question properly")
        
    return {
        "raw_input" : raw,
        "sanitised_input": raw if status =="SAFE" else "",
        "guardrail_status": status,
        "guardrail_reason": reason,
    }


_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)
_PYTHON_HEURISTIC_RE = re.compile(r"^\s*(def |import |from |print\(|class |for |while )", re.MULTILINE)


_CODE_NATIVE_TOPIC_KEYWORDS = ("python", "oop", "sql", "big o", "complexity", "algorithm", "data structure")

_CODE_ASK_PHRASING_RE = re.compile(
    r"\b(implement (a|an|the) (function|program|query|class|script|method|algorithm|code)"
    r"|write (a|an|the) (function|program|query|class|script|method|code))\b",
    re.IGNORECASE,
)


def is_code_native_topic(topic: str) -> bool:
    topic_lower = topic.lower()
    return any(kw in topic_lower for kw in _CODE_NATIVE_TOPIC_KEYWORDS)


def question_asks_for_code(question: str) -> bool:
    return bool(_CODE_ASK_PHRASING_RE.search(question))


def should_use_code_path(state: AgentState) -> bool:
    """The single decision point for 'does this question expect a code
    answer', used by both execute_candidate_code and verify_technical_claim
    (as exact complements of each other).

    Primary signal: the explicit [CODE_EXPECTED] tag the router LLM was
    instructed to emit at question-generation time (see retrieve_question).
    This is more reliable than inferring intent from arbitrary phrasing
    after the fact, since it's a direct decision made by the same LLM that
    wrote the question, not a guess reconstructed from its wording.

    Fallback: if the tag is absent (question_expects_code is None - the
    router didn't include it, whether because it correctly judged no code
    is needed, or because it simply forgot), fall back to the topic-keyword
    and question-phrasing heuristics that existed before this tag was
    added. This keeps the existing safety net intact rather than trusting
    the router's tagging 100% of the time."""
    tagged = state.get("question_expects_code")
    if tagged is True:
        return True
    return is_code_native_topic(state["topic"]) or question_asks_for_code(state["question"])


def extract_code(answer: str) -> str | None:
    """Pulls Python code out of a candidate's answer, if present. Prefers
    a fenced ```code block```; falls back to treating the whole answer as
    code if it looks unmistakably like Python (multiple statement-leading
    lines) rather than prose that happens to mention 'print' once. Returns
    None if nothing that looks like real code is found - most answers on
    non-coding topics correctly produce None here and never touch the MCP
    tool at all."""
    fenced = _CODE_FENCE_RE.findall(answer)
    if fenced:
        return fenced[0].strip()

    statement_lines = len(_PYTHON_HEURISTIC_RE.findall(answer))
    if statement_lines >= 2:
        return answer.strip()

    return None


def _unwrap_exception_group(e: Exception) -> Exception:
    """anyio/asyncio TaskGroups (used internally by the mcp package's
    stdio transport) wrap failures in an ExceptionGroup, whose own str()
    is a useless "unhandled errors in a TaskGroup (1 sub-exception)" -
    drill into .exceptions to surface what actually broke instead."""
    real_error = e
    seen = set()
    while hasattr(real_error, "exceptions") and real_error.exceptions and id(real_error) not in seen:
        seen.add(id(real_error))
        real_error = real_error.exceptions[0]
    return real_error


def execute_candidate_code(state: AgentState) -> dict:
    """Detects Python code in the candidate's answer and, if found,
    actually runs it via the code-executor MCP tool - the agent's first
    real dynamic tool call, rather than a fixed pipeline step. The judge
    then sees real execution results (did it run, what did it print, did
    it error) instead of only reading code as text and guessing.

    Deliberately fails soft: if the MCP server isn't running, isn't
    installed, or the call errors for any other reason, this doesn't
    crash the session - it just proceeds without an execution result,
    same as if no code had been detected. Verifying code execution is a
    nice-to-have signal for the judge, not something session flow should
    depend on."""

    if state["guardrail_status"] == "BLOCKED":
        return {"code_detected": False, "code_execution_result": None}

    if not should_use_code_path(state):
        return {"code_detected": False, "code_execution_result": None}

    code = extract_code(state["sanitised_input"])
    if code is None:
        return {"code_detected": False, "code_execution_result": None}

    granted, reason = check_access(state["session_id"], "code_execution", "execute_candidate_code")
    if not granted:
        console.print(f"\n[dim]Code execution not granted this turn ({reason}) - scoring from text only.[/dim]")
        return {"code_detected": True, "code_execution_result": None}

    console.print("\n[dim]Code detected in answer, executing to verify...[/dim]")
    try:
        result = asyncio.run(mcp_execute_code(code))
    except Exception as e:
        real_error = _unwrap_exception_group(e)
        console.print(
            f"[dim]Code execution unavailable "
            f"({type(real_error).__name__}: {str(real_error)[:150]}) - "
            f"scoring from text only.[/dim]"
        )
        return {"code_detected": True, "code_execution_result": None}

    status = "ran successfully" if result.get("success") else "failed to run"
    console.print(f"[dim]Execution result: {status}[/dim]")
    if result.get("timed_out"):
        console.print(f"[dim]  -> timed out (exceeded execution limit)[/dim]")
    elif result.get("success"):
        stdout_preview = result.get("stdout", "").strip()[:300] or "(no output)"
        console.print(f"[dim]  -> stdout: {stdout_preview}[/dim]")
    else:
        stderr_preview = result.get("stderr", "").strip()[:300] or "(no error message captured)"
        console.print(f"[dim]  -> stderr: {stderr_preview}[/dim]")

    return {"code_detected": True, "code_execution_result": result}


def verify_technical_claim(state: AgentState) -> dict:
    """The complement to execute_candidate_code: for design/conceptual
    topics where writing runnable code was never the point, this searches
    the live web for the concept being tested, giving the judge a current
    reference beyond the static retrieved_context from the local
    knowledge base. Runs on exactly the topics execute_candidate_code
    skips (the two are gated by complementary conditions on purpose - each
    question gets the verification method suited to what it's actually
    asking for).

    The search query is built from the topic/question, not the
    candidate's raw answer - searching the candidate's own (possibly
    wrong) phrasing risks just confirming whatever they said. Searching
    the concept being tested gets an independent reference to compare
    against instead.

    Fails soft, same as execute_candidate_code: no results, no server, or
    any error just means scoring proceeds without a web-verified
    reference, same as before this feature existed."""

    if state["guardrail_status"] == "BLOCKED":
        return {"web_verification_result": None}

    if should_use_code_path(state):
        return {"web_verification_result": None}

    query = f"{state['topic']}: {state['question']}"[:300]

    granted, reason = check_access(state["session_id"], "web_search", "verify_technical_claim")
    if not granted:
        console.print(f"\n[dim]Web search not granted this turn ({reason}) - scoring from retrieved context only.[/dim]")
        return {"web_verification_result": None}

    console.print("\n[dim]Verifying topic against live web search...[/dim]")
    try:
        result = asyncio.run(mcp_search_web(query, 3))
    except Exception as e:
        real_error = _unwrap_exception_group(e)
        console.print(
            f"[dim]Web search unavailable "
            f"({type(real_error).__name__}: {str(real_error)[:150]}) - "
            f"scoring from retrieved context only.[/dim]"
        )
        return {"web_verification_result": None}

    if not result.get("found_results"):
        console.print("[dim]  -> no web results found for this query.[/dim]")
        return {"web_verification_result": None}

    console.print(f"[dim]  -> found {len(result.get('results', []))} result(s) via {result.get('provider')}[/dim]")
    return {"web_verification_result": result}


def evaluate_answer(state: AgentState) -> dict:
    """The judge LLM node. Scores the answers from 1 to 10 and explains what's missing.
    Uses a separate LLM call so the evaluator is independent from the answer  - mimicking production eval pipelines."""

    if state["guardrail_status"] == "BLOCKED":
        return {"score": 0, "feedback":"Input was blocked by guardrail. Please answer the question properly"}

    answer_for_judge = state["sanitised_input"]

    exec_result = state.get("code_execution_result")
    if exec_result is not None:
        answer_for_judge = build_execution_grounded_answer(state["sanitised_input"], exec_result)

    context_for_judge = state["retrieved_context"]
    web_result = state.get("web_verification_result")
    if web_result is not None and web_result.get("results"):

        web_snippets = "\n".join(
            f"- {r['title']}: {r['snippet']}"
            for r in web_result["results"] if r.get("snippet")
        )
        context_for_judge = (
            f"{state['retrieved_context']}\n\n"
            f"[SUPPLEMENTARY LIVE WEB REFERENCE for '{state['topic']}' - "
            f"current information, not from the candidate, use to check "
            f"the retrieved context above isn't stale or incomplete]:\n"
            f"{web_snippets}"
        )

    llm = make_llm("eval")
    score, feedback = score_answer(
        llm,
        question=state["question"],
        context=context_for_judge,
        answer=answer_for_judge,
    )

    colour = "green" if score >= PASS_THRESHOLD else "yellow" if score>=5 else "red"
    console.print(f"\n[{colour}]Score: {score}/10[/{colour}]")
    console.print(f"{feedback}")

    log_turn(
        session_id = state["session_id"],
        topic = state["topic"],
        question = state["question"],
        answer = state["sanitised_input"],
        score = score,
        feedback = feedback,
    )

    return {"score": score, "feedback": feedback}
    
def decide_next(state: AgentState) -> dict:
    """
    The routing node. This is where LangGraph's conditional edges come into play"""

    retry_count = state.get("retry_count", 0)

    if state["guardrail_status"] == "BLOCKED":
        if retry_count >= MAX_RETRIES:
            console.print("Max retries reached after blocked input. Moving on.\n")
            remaining = state["topics_remaining"][1:]
            return {
                "next_action": "advance",
                "topics_remaining": remaining,
                "retry_count": 0,
            }
        return {
            "next_action": "retry",
            "retry_count": retry_count + 1,
        }

    score = state["score"]
    
    if score>=PASS_THRESHOLD:
        console.print(f"\nPASSED! Moving to next topic.")
        remaining = state["topics_remaining"][1:]
        completed = state["topics_completed"] + [state["topic"]]
        return {
            "next_action" : "advance",
            "topics_remaining" : remaining,
            "topics_completed" : completed,
            "retry_count": 0,
        }

    if retry_count >= MAX_RETRIES:
        console.print(f"Max retries reached. Moving on.\n")
        remaining = state["topics_remaining"][1:]
        return {
            "next_action": "advance",
            "topics_remaining" : remaining,
            "retry_count" : 0,
        }
    
    console.print(
        f"\nScore below threshold ({score}/ {PASS_THRESHOLD})."
        f"Let's try a different angle. (Attempt {retry_count + 1}/{MAX_RETRIES})\n"
    )

    return {
        "next_action" : "retry",
        "retry_count" : retry_count+1
    }

def summarise_session(state: AgentState) -> dict:
    """Runs at the end of all topics"""
    completed = state.get("topics_completed", [])

    console.print(Panel(
        f"Session Complete!\n\n"
        f"Topics covered: {len(completed)}\n"
        f"Topics passed: {', '.join(completed) if completed else 'None yet'}\n\n"
        f"Run python evaluation/dashboard.py to see score trends and weak topics",
        title="Session Summary",
        border_style="green"
    ))
    return {"next_action": "end"}