FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

WORKDIR /app

# CPU-only torch first (the default wheel pulls multi-GB CUDA libs), then
# the rest of the pinned dependencies.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Secrets (.env) are NOT baked in - pass them at runtime (see docker-compose.yml).
# Default process: the LLM gateway. The interactive CLI runs via
# `docker compose run --rm app python main.py`.
EXPOSE 8000
CMD ["uvicorn", "gateway.server:app", "--host", "0.0.0.0", "--port", "8000"]
