# syntax=docker/dockerfile:1
# ---- build stage: install pinned deps into a venv ----
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements.txt .
RUN pip install -r requirements.txt

# ---- runtime stage: slim image, non-root user ----
FROM python:3.12-slim AS runtime
LABEL org.opencontainers.image.title="telco-churn-api" \
      org.opencontainers.image.description="Mini production ML system: Telco churn prediction"
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ML_ARTIFACT_DIR=/app/artifacts \
    ML_DATA_DIR=/app/data \
    ML_REPORT_DIR=/app/reports \
    WEB_CONCURRENCY=2
RUN useradd --create-home --uid 10001 appuser
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY src/ src/
COPY serving/ serving/
COPY tests/ tests/
COPY pytest.ini ./
# Trained artifacts are baked in so the image is self-contained and immutable;
# mount a volume over /app/artifacts to serve a different model version.
COPY artifacts/ artifacts/
RUN mkdir -p data reports && chown -R appuser:appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=2).status==200 else 1)"
CMD ["sh", "-c", "uvicorn serving.app:app --host 0.0.0.0 --port 8000 --workers ${WEB_CONCURRENCY}"]
