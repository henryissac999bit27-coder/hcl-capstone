FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=7860 \
    UVICORN_RELOAD=false

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api.py main.py config.yaml ./
COPY src ./src
COPY ui ./ui
COPY knowledge_base/final-corpus ./knowledge_base/final-corpus

RUN mkdir -p /app/data && chmod -R 777 /app

EXPOSE 7860

CMD ["python", "main.py"]
