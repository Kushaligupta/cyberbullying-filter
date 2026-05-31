FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY saved_models/ ./saved_models/

ENV MODEL_DIR=./saved_models/hatebert_finetuned
ENV LE_PATH=./saved_models/label_encoder.pkl
ENV META_PATH=./saved_models/model_meta.json
ENV MAX_LEN=128
ENV RATE_LIMIT_RPM=60
# Set API_KEY for production auth:
# ENV API_KEY=your-secret-key

EXPOSE 8000

# Security: run as an unprivileged system user — never as root inside the container
RUN useradd --system --no-create-home --shell /bin/false appuser \
    && chown -R appuser:appuser /app
USER appuser

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
