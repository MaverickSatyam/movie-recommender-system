# 1. Use a Python base image
FROM python:3.11-slim

# 2. Set the working directory
WORKDIR /app

# 3. Install system dependencies for pandas/numpy
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 4. Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy your application code and data files
# This includes app.py, movies_enriched.csv, and embeddings_enriched.pkl
COPY . .

# 6. Set the port for Render
# Render dynamically assigns a port, so we use the $PORT variable
ENV PORT=8080
EXPOSE 8080

# 7. Start FastAPI using uvicorn
CMD uvicorn app:app --host 0.0.0.0 --port $PORT