FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TZ=America/Chicago
RUN apt-get update && apt-get install -y --no-install-recommends tzdata ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY bot ./bot
COPY backtests ./backtests
COPY tests ./tests
COPY config.yaml events.yaml ./
RUN useradd -m bot && mkdir -p data logs && chown -R bot:bot /app
USER bot
CMD ["python", "-m", "bot", "run"]
