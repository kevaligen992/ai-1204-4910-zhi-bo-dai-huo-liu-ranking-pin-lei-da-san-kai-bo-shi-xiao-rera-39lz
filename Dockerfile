FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    LIVE_RERANK_DB_PATH=/app/data/live_room_rerank.sqlite3 \
    LIVE_RERANK_HOST=0.0.0.0 \
    LIVE_RERANK_PORT=8000

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY configs ./configs
COPY docs ./docs
COPY sample_data ./sample_data
COPY src ./src
COPY tests ./tests

RUN mkdir -p /app/data /app/exports

EXPOSE 8000

CMD ["python3", "-m", "live_room_rerank.api"]
