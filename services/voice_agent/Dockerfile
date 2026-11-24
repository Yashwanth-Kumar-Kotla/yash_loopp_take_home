FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --extra voice --no-install-project
COPY core core
COPY services services
COPY data data
COPY pricing.yaml* ./
RUN uv sync --frozen --no-dev --extra voice
# Bake VAD + turn-detector weights into the image (no download on cold start)
RUN uv run --no-sync python -m services.voice_agent.worker download-files
CMD ["uv", "run", "--no-sync", "python", "-m", "services.voice_agent.worker", "start"]
