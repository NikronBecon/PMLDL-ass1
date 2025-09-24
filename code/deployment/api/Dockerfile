FROM python:3.10-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libjpeg62-turbo-dev zlib1g-dev && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY code/deployment/api /app/code/deployment/api
# УДАЛЕНО: COPY models /app/models  (модель придёт томом)

EXPOSE 8000
CMD ["uvicorn", "main:app", "--app-dir", "/app/code/deployment/api", "--host", "0.0.0.0", "--port", "8000"]
