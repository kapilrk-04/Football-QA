FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    GRADIO_SERVER_NAME=0.0.0.0 \
    FOOTQA_DB_PATH=/data/match_db.sqlite3

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY core core
COPY pipeline pipeline
COPY skills skills
COPY scripts scripts
COPY training training
COPY app.py .
COPY match_db.sqlite3 /app/seed/match_db.sqlite3
COPY docker/seed-db.sh /usr/local/bin/seed-db

RUN useradd --create-home --uid 1000 app && mkdir /data && chown app /data
USER app
VOLUME /data
EXPOSE 7860
CMD ["python", "app.py"]
