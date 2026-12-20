FROM python:3.13-slim AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HOME=/tmp/hf HOME=/tmp
WORKDIR /srv
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY api.py inference.py ./
EXPOSE 8000
CMD ["uvicorn","api:app","--host","0.0.0.0","--port","8000","--workers","1","--no-access-log","--no-proxy-headers","--limit-concurrency","64","--timeout-keep-alive","5","--timeout-graceful-shutdown","60"]

FROM runtime AS baseline
COPY route.py expanded_weights.json ./
ENV BACKEND=baseline
USER 10001:10001

FROM runtime AS v2
RUN pip install --no-cache-dir torch==2.12.1 transformers==5.20.2 safetensors==0.8.0
COPY v2/adapter_model.safetensors v2/adapter_config.json v2/prompt.txt ./v2/
ENV BACKEND=v2
USER 10001:10001
