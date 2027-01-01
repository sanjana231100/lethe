FROM python:3.12.16-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken \
    MOCK=1 \
    LLM_PROVIDER=mock

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')" \
    && chmod -R a+rX /opt/tiktoken

COPY lethe ./lethe
COPY dashboard ./dashboard
COPY baseline ./baseline
COPY data ./data
COPY fixtures ./fixtures
COPY missions ./missions

RUN groupadd --gid 10001 lethe \
    && useradd --uid 10001 --gid lethe --no-create-home --shell /usr/sbin/nologin lethe \
    && mkdir -p /app/.lethe_state \
    && chown lethe:lethe /app/.lethe_state

USER 10001:10001

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "dashboard.app:app", "--host", "0.0.0.0", "--port", "8000"]
