# SETU field service. Build:  docker build -t setu .
# Run:    see deploy/docker-compose.yml (state lives in the /var/lib/setu volume)
FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    SETU_STATE_DIR=/var/lib/setu SETU_CACHE_DIR=/var/lib/setu/cache

WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY configs ./configs
COPY dashboard ./dashboard
RUN pip install --no-deps -e . \
 && useradd --system --uid 10001 --home-dir /var/lib/setu setu \
 && mkdir -p /var/lib/setu && chown setu:setu /var/lib/setu

USER setu
VOLUME ["/var/lib/setu"]
EXPOSE 8090

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8090/healthz', timeout=4).status==200 else 1)"

# 0.0.0.0 inside the container; the service itself refuses to start there
# without operator tokens (create them with `docker compose run setu token ...`).
ENTRYPOINT ["python", "-m", "setu"]
CMD ["serve", "--live", "--host", "0.0.0.0", "--port", "8090"]
