FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_LINK_MODE=copy
WORKDIR /app
RUN pip install --no-cache-dir uv==0.12.5
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev
COPY data/documents ./data/documents
COPY scripts ./scripts
COPY evaluations ./evaluations
RUN useradd --uid 10001 --create-home app && mkdir -p /app/data/generated && chown app:app /app/data/generated
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s CMD ["/app/.venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"]
CMD ["/app/.venv/bin/uvicorn", "analytics_agent.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
