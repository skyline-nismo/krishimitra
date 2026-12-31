FROM node:24-bookworm-slim AS web-build
WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.14-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.14 /uv /usr/local/bin/uv
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock ./
COPY src/krishimitra/ ./src/krishimitra/
RUN uv sync --frozen --no-dev --no-editable
RUN python -c "from krishimitra.inference import LABELS; assert LABELS.is_file(), LABELS"
COPY model/manifest.json ./model/manifest.json
COPY scripts/fetch_model.py ./scripts/fetch_model.py

ARG FETCH_MODEL=false
RUN if [ "$FETCH_MODEL" = "true" ]; then python scripts/fetch_model.py; fi

COPY LICENSE ./
COPY --from=web-build /app/web/dist ./web/dist
RUN groupadd --system krishimitra && useradd --system --gid krishimitra krishimitra
USER krishimitra
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c 'import os, urllib.request; urllib.request.urlopen("http://127.0.0.1:" + (os.getenv("PORT") or "8000") + "/healthz", timeout=3).close()'
CMD ["sh", "-c", "exec krishimitra serve --host \"${KRISHIMITRA_HOST:-0.0.0.0}\" --port \"${PORT:-8000}\""]
