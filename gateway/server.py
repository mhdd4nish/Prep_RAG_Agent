import os
import time
import json
import sqlite3
from datetime import datetime, timezone
from collections import defaultdict

import httpx
import uvicorn
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="LLM Gateway", version="1.0.0")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE = "https://api.openai.com"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_BASE = "https://generativelanguage.googleapis.com"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_BASE = "https://api.groq.com/openai/v1"  # OpenAI-compatible - no reshaping needed, unlike Gemini

# Local model route (Ollama). Ollama exposes an OpenAI-compatible
# /v1/chat/completions endpoint natively, so unlike the Gemini route this
# needs no request/response reshaping - it's forwarded through as-is.
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

DB_PATH = os.path.join(os.path.dirname(__file__), "gateway_log.db")


RATE_LIMITS={
    "gpt-4o-mini": 60,
    "gpt-4o": 20,
    "gemini-2.5-flash": int(os.getenv("RATE_LIMIT_GEMINI_FLASH", 8)),
    "gemini-3.1-flash-lite": int(os.getenv("RATE_LIMIT_GEMINI_FLASH_LITE", 12)),
    "llama-3.3-70b-versatile": int(os.getenv("RATE_LIMIT_GROQ", 20)),
    "default": 20,
}

_call_counts: dict[str, list[float]] = defaultdict(list)

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS gateway_log (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp       TEXT NOT NULL,
            model           TEXT,
            prompt_tokens   INTEGER,
            completion_tokens   INTEGER,
            total_tokens    INTEGER,
            estimated_cost_usd  REAL,
            latency_ms      INTEGER,
            status_code     INTEGER,
            caller          TEXT
        )
    """)
    conn.commit()
    conn.close()

def log_request(model, prompt_tok, completion_tok, latency_ms, status_code, caller="unknown"):
    total= (prompt_tok or 0) + (completion_tok or 0)
    cost = estimate_cost(model, prompt_tok or 0, completion_tok or 0)

    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO gateway_log
            (timestamp, model, prompt_tokens, completion_tokens, total_tokens, estimated_cost_usd, latency_ms, status_code, caller)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (datetime.now(timezone.utc).isoformat(), model, prompt_tok, completion_tok, total, round(cost, 6), latency_ms, status_code, caller))
    conn.commit()
    conn.close()

def estimate_cost(model: str, prompt_tok: int, completion_tok: int) -> float:
    """Rough cost estimate per model. NOTE: Gemini rates are hardcoded to
    $0 assuming free-tier usage. If you ever move to a paid Gemini tier,
    these rates need updating or /stats and the dashboard will silently
    under-report real spend. Local (Ollama) models are always $0 -
    genuinely free, since it's your own hardware, not a vendor quota."""
    rates = {
        "gpt-4o-mini":      (0.00015, 0.00060),
        "gpt-4o":           (0.0025,  0.0100),
        "gemini-2.5-flash": (0.0,     0.0),   # free tier
        "gemini-3.1-flash-lite":   (0.0,     0.0),   # free tier (lower daily quota)
       
        "llama-3.3-70b-versatile": (0.0, 0.0),
    }
    if model.startswith("local:"):
        return 0.0
    cost_in, cost_out = rates.get(model, (0.00015, 0.00060))
    return (prompt_tok/ 1000*cost_in) + (completion_tok/1000*cost_out)

#Rate Limiter

def check_rate_limit(model: str):
    """Sliding window rate limiter."""
    now=time.time()
    window = 60
    limit = RATE_LIMITS.get(model, RATE_LIMITS["default"])
    #remove timestamps older than window
    _call_counts[model] = [t for t in _call_counts[model] if now - t < window]

    if len(_call_counts[model]) >= limit:
        # The window will next have room once its oldest call ages out.
        oldest_call = min(_call_counts[model])
        retry_after = max(1, round(window - (now - oldest_call)))
        raise HTTPException(
            status_code = 429,
            detail= f"Rate limit exceeded for model '{model}': "
                    f"{limit} calls/minute. Wait before retrying.",
            headers={"Retry-After": str(retry_after)},
        )
    _call_counts[model].append(now)

@app.post("/v1/chat/completions")
async def proxy_chat(request: Request):
    body = await request.json()
    model = body.get("model", "gemini-2.5-flash")
    caller = request.headers.get("X-Caller", "unknown")

    #check rate limit
    check_rate_limit(model)

    headers = {
        "Authorization" : f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }

    start = time.time()
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            f"{OPENAI_BASE}/v1/chat/completions",
            headers=headers,
            json=body
        )
    latency_ms = int((time.time() - start) * 1000)

    prompt_tok = completion_tok = 0
    try:
        data = response.json()
        usage = data.get("usage", {})
        prompt_tok = usage.get("prompt_tokens", 0)
        completion_tok = usage.get("completion_tokens", 0)
    except Exception:
        data = {}
    
    #log the call
    log_request(model, prompt_tok, completion_tok, latency_ms, response.status_code, caller)

    total = prompt_tok+completion_tok
    cost = estimate_cost(model, prompt_tok, completion_tok)
    print(
        f"[gateway] {model} | {latency_ms}ms | {total} tokens | ~${cost:.5f} | caller={caller}"
    )

    return JSONResponse(content = data, status_code= response.status_code)


#GEMINI endpoint

def messages_to_gemini_contents(messages: list) -> tuple[str | None, list]:
    """Converts openai style messages to gemini format"""

    system_instructions = None
    contents=[]
    for msg in messages:
        role = msg.get("role")
        text = msg.get("content", "")
        if role == "system":
            system_instructions = text
        elif role == "user":
            contents.append({"role":"user", "parts":[{"text": text}]})
        elif role == "assistant":
            contents.append({"role":"model", "parts":[{"text":text}]})
    
    return system_instructions, contents

@app.post("/gemini/v1/chat/completions")
async def proxy_gemini_chat(request: Request):
    body = await request.json()
    model = body.get("model", "gemini-2.5-flash")
    caller = request.headers.get("X-Caller", "unknown")
    temperature = body.get("temperature", 0.3)
    max_tokens = body.get("max_tokens")

    check_rate_limit(model)

    system_instruction, contents = messages_to_gemini_contents(body.get("messages", []))

    gemini_body = {
        "contents": contents,
        "generationConfig": {"temperature": temperature},
    }
    if max_tokens:
        gemini_body["generationConfig"]["maxOutputTokens"] = max_tokens
    if system_instruction:
        gemini_body["systemInstruction"] = {"parts": [{"text": system_instruction}]}

    url = f"{GEMINI_BASE}/v1beta/models/{model}:generateContent?key={GEMINI_API_KEY}"

    start = time.time()
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(url, json=gemini_body)
    latency_ms = int((time.time() - start) * 1000)

    # Parse Gemini's response shape
    prompt_tok = completion_tok = 0
    reply_text = ""
    try:
        raw = response.json()
        usage = raw.get("usageMetadata", {})
        prompt_tok = usage.get("promptTokenCount", 0)
        completion_tok = usage.get("candidatesTokenCount", 0)
        candidates = raw.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            reply_text = "".join(p.get("text", "") for p in parts)
    except Exception:
        raw = {}

    log_request(model, prompt_tok, completion_tok, latency_ms, response.status_code, caller)

    total = prompt_tok + completion_tok
    print(
        f"[gateway:gemini] {model} | {latency_ms}ms | "
        f"{total} tokens | caller={caller}"
    )

    # Reshape into an OpenAI-style response so calling code can parse
    # response.choices[0].message.content the same way regardless of provider.
    openai_shaped = {
        "choices": [{"message": {"role": "assistant", "content": reply_text}}],
        "usage": {
            "prompt_tokens": prompt_tok,
            "completion_tokens": completion_tok,
            "total_tokens": total,
        },
        "model": model,
    }
    return JSONResponse(content=openai_shaped, status_code=response.status_code)


@app.get("/stats")
def get_stats():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("""
        SELECT 
            model,
            COUNT(*)            AS calls,
            SUM(total_tokens)   AS total_tokens,
            SUM(estimated_cost_usd) AS total_cost_usd,
            AVG(latency_ms)     AS avg_latency_ms
        FROM gateway_log
        GROUP BY model
        ORDER BY total_cost_usd DESC
    """).fetchall()
    conn.close()

    return {
        "by_model": [
            {
                "model": r[0],
                "calls": r[1],
                "total_tokens": r[2],
                "total_cost_usd": round(r[3], 5),
                "avg_latency_ms": round(r[4], 1),
            }
            for r in rows
        ]
    }

@app.get("/health")
def health():
    return {"status":"ok"}

#GROQ endpoint

@app.post("/groq/v1/chat/completions")
async def proxy_groq_chat(request: Request):
    """Proxies to Groq's OpenAI-compatible API. Unlike Gemini, no request/
    response reshaping is needed - Groq speaks the same shape as OpenAI
    natively, so this mirrors the plain /v1 route almost exactly, just
    pointed at Groq's base URL and key."""
    body = await request.json()
    model = body.get("model", "llama-3.3-70b-versatile")
    caller = request.headers.get("X-Caller", "unknown")

    check_rate_limit(model)

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    start = time.time()
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            f"{GROQ_BASE}/chat/completions",
            headers=headers,
            json=body,
        )
    latency_ms = int((time.time() - start) * 1000)

    prompt_tok = completion_tok = 0
    try:
        data = response.json()
        usage = data.get("usage", {})
        prompt_tok = usage.get("prompt_tokens", 0)
        completion_tok = usage.get("completion_tokens", 0)
    except Exception:
        data = {}

    log_request(model, prompt_tok, completion_tok, latency_ms, response.status_code, caller)

    total = prompt_tok + completion_tok
    print(
        f"[gateway:groq] {model} | {latency_ms}ms | {total} tokens | caller={caller}"
    )

    return JSONResponse(content=data, status_code=response.status_code)

#LOCAL (Ollama) endpoint

@app.post("/local/v1/chat/completions")
async def proxy_local_chat(request: Request):
    """Proxies to a local Ollama instance. No rate limiting here on
    purpose: unlike the cloud providers, there's no vendor-side quota to
    protect against - the real constraint is your own hardware, which
    self-throttles naturally through latency instead of throwing 429s.
    Client-side model names are expected as 'local:<ollama-model>' (e.g.
    'local:llama3.1:8b') so they're clearly distinguishable from cloud
    models in the logs and /stats output; the 'local:' prefix is stripped
    before forwarding to Ollama, which doesn't know about it."""
    body = await request.json()
    requested_model = body.get("model", "local:llama3.1:8b")
    ollama_model = requested_model.removeprefix("local:")
    caller = request.headers.get("X-Caller", "unknown")

    forward_body = {**body, "model": ollama_model}

    start = time.time()
    try:
        async with httpx.AsyncClient(timeout=180) as client:  # local inference on CPU can be slow, longer timeout than cloud routes
            response = await client.post(
                f"{OLLAMA_BASE}/v1/chat/completions",
                json=forward_body,
            )
        latency_ms = int((time.time() - start) * 1000)
        data = response.json()
        status_code = response.status_code
    except httpx.ConnectError:
        latency_ms = int((time.time() - start) * 1000)
        status_code = 503
        data = {
            "error": {
                "message": (
                    f"Could not reach Ollama at {OLLAMA_BASE}. "
                    "Is it running? Try `ollama serve` in a terminal, "
                    "and check the model is pulled with `ollama pull "
                    f"{ollama_model}`."
                )
            }
        }

    prompt_tok = completion_tok = 0
    if status_code == 200:
        usage = data.get("usage", {})
        prompt_tok = usage.get("prompt_tokens", 0)
        completion_tok = usage.get("completion_tokens", 0)

    log_request(requested_model, prompt_tok, completion_tok, latency_ms, status_code, caller)

    total = prompt_tok + completion_tok
    print(
        f"[gateway:local] {requested_model} | {latency_ms}ms | "
        f"{total} tokens | caller={caller}"
    )

    return JSONResponse(content=data, status_code=status_code)

#ENTRY
if __name__=="__main__":
    init_db()
    print("LLM Gateway running on http://localhost:8000")
    print("Stats available at http://localhost:8000/stats")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level = "warning")