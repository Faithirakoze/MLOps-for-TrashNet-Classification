FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt

COPY src ./src
COPY web_app ./web_app
COPY models ./models
COPY data/holdout ./data/holdout
COPY run_pipeline.py ./run_pipeline.py

RUN mkdir -p /app/data/retraining_uploads

ENV PORT=8501
EXPOSE 8501

CMD ["sh", "-c", "streamlit run web_app/app.py --server.port=${PORT} --server.address=0.0.0.0"]