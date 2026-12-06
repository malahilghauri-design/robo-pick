FROM python:3.11-slim

WORKDIR /app

# PyBullet needs a GL library for the tiny renderer
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY tests/ ./tests/
COPY assets/ ./assets/

ENV PYTHONPATH=/app/src
ENV OMP_NUM_THREADS=4

CMD ["python", "-m", "pytest", "tests/", "-q"]
