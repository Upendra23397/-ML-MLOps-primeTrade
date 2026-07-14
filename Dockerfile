FROM python:3.9-slim

WORKDIR /app

# Install dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and required data/config
COPY run.py .
COPY config.yaml .
COPY data.csv .

# Default command: run exactly as specified, no hard-coded host paths.
# All paths below are relative to /app inside the container.
CMD ["python", "run.py", "--input", "data.csv", "--config", "config.yaml", "--output", "metrics.json", "--log-file", "run.log"]
