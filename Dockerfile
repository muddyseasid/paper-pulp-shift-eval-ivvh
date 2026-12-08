FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PAPER_PULP_HOST=0.0.0.0 \
    PAPER_PULP_PORT=8000 \
    PAPER_PULP_DB_PATH=/app/data/paper_pulp_vault.sqlite3 \
    PAPER_PULP_CONTRACT_PATH=/app/configs/pulp_feature_contract.json \
    PAPER_PULP_BASELINE_PATH=/app/configs/wire_baseline_seed.json \
    PAPER_PULP_AUDIT_EXPORT_DIR=/app/exports

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY configs ./configs
COPY docs ./docs
COPY sample_data ./sample_data
COPY src ./src
COPY tests ./tests

RUN mkdir -p /app/data /app/exports

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=5s --retries=3 \
    CMD ["python3", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3).read()"]

CMD ["python3", "-m", "paper_pulp_feats.server"]
