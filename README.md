# Placement Prep Agent

A LangGraph-based mock interview agent: hybrid RAG (FAISS + BM25 with RRF
fusion) retrieves interview questions by topic, an LLM judge scores your
answers against retrieved reference context, and guardrails filter
adversarial/injected input before it ever reaches the graph. All LLM
traffic — router and judge alike — is routed through a small custom
gateway that handles provider translation, rate limiting, and cost/token
logging.

## Architecture

```
main.py (CLI)
  -> agents/graph.py       LangGraph state machine
       -> agents/nodes.py  retrieve_question, evaluate_answer, decide_next
       -> guardrails/checker.py   regex + LLM classifier, blocks before scoring
       -> utils/retriever.py      hybrid FAISS+BM25 retrieval, RRF fusion
       -> mcp_server/code_executor.py    MCP tool: sandboxed code execution
                                          (routed here when the router LLM
                                          tags the question [CODE_EXPECTED]
                                          at generation time; falls back to
                                          topic-keyword/question-phrasing
                                          heuristics if the router omits the
                                          tag - see agents/nodes.py:
                                          should_use_code_path())
       -> mcp_server/web_search.py       MCP tool: live web search
                                          (the complementary path - runs
                                          whenever the code-execution path
                                          above does not, verifying design/
                                          architecture claims against
                                          current sources instead of only
                                          the static knowledge base)
  -> gateway/server.py      FastAPI gateway: /v1 (OpenAI), /gemini/v1, /groq/v1, /local/v1 (Ollama)
  -> evaluation/            judge prompt, calibration harness, dashboard
```

## Judge provider: Groq by default, local and cloud as alternatives

The judge LLM (the thing that scores your answers) can run against Groq
(cloud, free tier), a local Ollama model, or Gemini. **The default is
Groq**, using `llama-3.3-70b-versatile`.

Full honesty on how this default was chosen and validated - all three
providers were calibrated against the hand-labeled gold set before being
trusted, not adopted on assumption:

- **Local (`llama3.1:8b`)** was calibrated first (0.921 Spearman
  correlation) before being made the original default - see
  `evaluation/RUBRIC.md`.
- **Groq (`llama-3.3-70b-versatile`)** was adopted afterward, mainly to
  get cloud-quality inference (Groq's models are meaningfully larger -
  70B vs. the local 8B - and faster) without hitting the free-tier
  fragility this project ran into repeatedly with Gemini early on.
  Groq's free tier requires no card and currently sits around 30
  requests/minute per model with a daily cap in the low thousands -
  generous enough that a full prep session shouldn't come close to it,
  though exact numbers do shift over time (see `gateway/server.py`'s
  rate-limit comments).
- **Groq's calibration is complete and current**: 0.909 Spearman
  correlation, 96.3% within-±1 agreement with human scoring, and the
  tightest run-to-run consistency of all three providers tested
  (stdev 0.02, vs. 0.14 for local). This is a real, current, citable
  number for the model actually deployed - re-run
  `python evaluation/calibration.py` any time the judge prompt changes,
  since a prompt edit invalidates the cached results for whichever
  provider is active (the calibration cache is keyed on a hash of the
  prompt, so this happens automatically - stale results are never
  silently reused).

Both `local` and `gemini` remain fully supported - set `LLM_PROVIDER` in
`.env` to whichever fits your situation. All three paths use the exact
same judge prompt (`evaluation/judge.py`), so switching providers doesn't
change what's being asked of the model, only which model answers it.

## Setup

Requires Python 3.12.

```bash
uv sync                    # or: python3.12 -m venv .venv && pip install -r requirements.txt
```

Copy `.env.example` to `.env` if you don't already have one, and fill in
whichever provider(s) you plan to use.

### Vector store

`data/vectorstore/` (FAISS index, BM25 index, chunk store) is not tracked
in git - it's a build artifact, not source. Generate it locally with:

```bash
python utils/ingest.py
```

This reads whatever's in `data/raw/` and writes the FAISS + BM25 indexes
and chunk pickle that `utils/retriever.py` loads at runtime.

### Groq judge (default)

1. Get a free Groq API key (no card required): https://console.groq.com
2. Set `GROQ_API_KEY` in `.env`
3. Leave `LLM_PROVIDER=groq` in `.env` (this is the default)

### Local judge (alternative - no cloud account needed at all)

1. Install Ollama: https://ollama.com/download
2. `ollama pull llama3.1:8b`
3. Set `LLM_PROVIDER=local` in `.env`

### Cloud judge - Gemini (alternative)

1. Get a Gemini API key: https://aistudio.google.com/apikey
2. Set `GEMINI_API_KEY` in `.env`
3. Set `LLM_PROVIDER=gemini` in `.env`

## Running

Start the gateway (keep this running in its own terminal):

```bash
uvicorn gateway.server:app --reload --port 8000
```

Run a session:

```bash
python main.py
```

Run judge calibration against the gold set:

```bash
python evaluation/calibration.py
```

View the evaluation dashboard (topic breakdown, gateway cost/latency,
judge calibration report):

```bash
python evaluation/dashboard.py
```

## On the custom gateway vs. an existing tool (LiteLLM)

Worth stating directly rather than leaving implicit: for a real production
system, [LiteLLM](https://github.com/BerriAI/litellm) would be the right
call over this hand-built gateway - it already unifies 100+ providers
behind one interface and has genuine automatic fallback/load-balancing
across providers, which this project's gateway does not (this project
only supports a manual provider switch via `LLM_PROVIDER` in `.env`, not
automatic failover).

Building the gateway from scratch here was a deliberate choice to
understand what a gateway actually needs to handle, not an assumption
that it's the better engineering choice in general. For this project's
actual scale - single local user, no multi-tenant billing - adopting
LiteLLM as a lightweight SDK call (`litellm.completion(...)`) would be
the right migration path, not their full self-hosted proxy server, which
requires Postgres or Redis for budget tracking and virtual keys - more
infrastructure than this project's current SQLite-based gateway has, not
less.

## Access governance for MCP tools

Once the agent could call real tools (code execution, web search), it had
something worth actually governing - which tool calls, invoked how often,
by which part of the system. `governance/policy.py` applies a few real
IGA (identity governance and administration) concepts to that, studied
through Saviynt's ISAA coursework:

- **Birthright vs. elevated access**: retrieval is granted to every
  session automatically. Code execution and web search are not - every
  single call passes a policy check first (`check_access()`), enforcing
  a per-session usage cap (`MAX_CODE_EXECUTIONS_PER_SESSION`,
  `MAX_WEB_SEARCHES_PER_SESSION`).
- **Zero-trust re-validation**: that check re-queries actual usage from
  disk on every call - there's no in-memory "already approved this
  session" flag anything could rely on getting stale or bypassed.
- **Access certification**: every grant *and* denial is logged
  (`governance/access_log.db`), queryable via `certification_report()`
  and visible in the evaluation dashboard.
- **Segregation of duties**: the nodes that can request elevated tool
  access (`execute_candidate_code`, `verify_technical_claim`) are
  architecturally separate from the node that decides pass/fail
  (`decide_next`) - the latter never imports or calls anything in
  `governance/`. This is a structural property of the code, not a
  runtime check, stated explicitly in `governance/policy.py`'s docstring
  as a design invariant to preserve.

Worth being precise about what this is and isn't: there's no actual
Saviynt product integration here - the ISAA certification is a
knowledge-validation credential, not a developer/API credential, so
there's nothing to integrate. This is the underlying identity-governance
*concepts* applied to a real privilege boundary this project actually
has, not a Saviynt product feature.

## Known limitations

- Rate limiting and session state are in-memory and reset when the
  gateway restarts.
- The gold set (27 items) covers 5 of the project's topic areas; adding
  genuinely different question formats (not just new CS topics) would
  benefit from a few new gold items - see `evaluation/RUBRIC.md`.
- **Gold-set labels are self-assigned, not independently verified.** The
  27 `human_score` values in `evaluation/gold_set.json` were hand-labeled
  by this project's author against the written rubric
  (`evaluation/RUBRIC.md`), before ever seeing a judge score - so the
  labels are *reproducible against a documented standard*. But
  "reproducible" and "independently verified" are different claims, and
  only the first is true here: there is no second, independent rater
  behind the calibration numbers (Spearman correlation, within-±1
  agreement, etc.), so those numbers measure agreement with one person's
  judgment, not inter-rater reliability. A more rigorous version would
  have a second labeler score the same 27 items blind and report
  agreement between the two human labels as a baseline the judge is
  compared against.
- No authentication on the gateway - fine for local single-user use, not
  meant to be exposed publicly as-is.
- **Code execution runs in the same Python environment as the project
  itself** (see `mcp_server/code_executor.py`), which has LangChain/RAG
  dependencies, not deep learning frameworks. Code answers that use
  TensorFlow/Keras/PyTorch will fail to execute regardless of whether the
  design is correct - the judge is instructed to recognize this
  (missing-import/module errors are weighed differently from genuine
  logic errors, see `evaluation/judge.py`), but this is a real gap, not
  a fully solved problem. The "overfitting and regularisation" topic in
  particular tends to produce neural-network-shaped answers, so this
  comes up often for that topic specifically. A more complete fix would
  run the executor in its own environment/container with the relevant ML
  libraries installed, separate from the main project's dependencies.
- **Code execution can fail on certain Unicode characters (e.g. emoji) in
  a candidate's own code**, on Windows specifically - the OS's default
  console encoding (`cp1252`/"charmap") can't represent most non-ASCII
  characters, and this can surface at several points in the subprocess
  boundary. A fix exists (forcing UTF-8 explicitly via `PYTHONIOENCODING`/
  `PYTHONUTF8` and explicit `encoding="utf-8"` on the subprocess call) but
  was deliberately not adopted - assessed as a low-probability edge case
  in real interview-answer code, not worth the added complexity.
