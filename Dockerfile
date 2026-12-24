FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HS_HOST=0.0.0.0 \
    HS_PORT=8000

WORKDIR /app

COPY halfsecond-studio/requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir --upgrade pip \
 && python -m pip install --no-cache-dir numpy fastapi uvicorn pydantic

COPY HalfSecond/ ./HalfSecond/
COPY halfsecond-studio/ ./halfsecond-studio/

RUN mkdir -p /app/halfsecond-studio/data/runs /app/halfsecond-studio/results

# Run as non-root user for container hardening
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=4s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"

CMD ["python", "halfsecond-studio/backend/run_server.py", "--host", "0.0.0.0", "--port", "8000"]
