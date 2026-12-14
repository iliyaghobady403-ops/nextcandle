FROM python:3.15-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
WORKDIR /app
COPY pyproject.toml README.md LICENSE nextcandle.example.toml ./
COPY nextcandle ./nextcandle
RUN pip install --no-cache-dir . && useradd -m bot && mkdir -p /app/runs && chown bot /app/runs
USER bot
EXPOSE 8710
# publish with -p 127.0.0.1:8710:8710 so the dashboard stays on your machine
CMD ["nextcandle", "paper", "--host", "0.0.0.0"]
