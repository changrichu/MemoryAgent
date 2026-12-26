FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 先拷打包元数据,利用层缓存装依赖(core+embeddings)
COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
RUN pip install --no-cache-dir ".[core,embeddings]"

COPY scripts/ scripts/
COPY examples/ examples/
COPY eval/ eval/

EXPOSE 8000

CMD ["uvicorn", "ragagent.main:app", "--host", "0.0.0.0", "--port", "8000"]
