# Lightweight Dockerfile for Hugging Face Spaces (BIFOLD Service)
FROM python:3.10-slim

WORKDIR /app

# Install git and system libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Clone reBEN repository to make the official BIFOLD architecture importable
RUN git clone --depth 1 https://git.tu-berlin.de/rsim/reben-training-scripts.git /app/reben-training-scripts
ENV PYTHONPATH="/app/reben-training-scripts:${PYTHONPATH}"

# Copy application code
COPY app.py .

# Expose Hugging Face Space standard port 7860
EXPOSE 7860

# Run FastAPI app
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
