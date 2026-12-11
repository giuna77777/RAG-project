FROM python:3.11-slim

# faiss-cpu needs libgomp1 at runtime (OpenMP), and build tools help pip wheels
# for numpy/faiss resolve cleanly on slim base images.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /code

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Storage directory for the persisted FAISS index + metadata.
# Mount a volume here in production so the index survives container restarts.
RUN mkdir -p /code/storage

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
