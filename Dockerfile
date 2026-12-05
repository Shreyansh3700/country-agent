FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
RUN useradd -m appuser
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\",\"8000\")}/health')"
# exec: uvicorn replaces sh as PID 1, so it receives SIGTERM and shuts down gracefully
# (finishes in-flight requests, runs the lifespan cleanup) instead of being SIGKILLed.
# No --proxy-headers: the app reads X-Forwarded-For itself, trusting only the
# TRUSTED_PROXY_HOPS rightmost entries (see client_ip_resolver in app/main.py).
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --timeout-graceful-shutdown 20"]
