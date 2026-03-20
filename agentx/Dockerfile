# ==================================================
# AgentX - Docker Image
# Multi-stage build for production deployment
# ==================================================

FROM python:3.12-slim AS base

# Prevent Python from writing .pyc files and enable unbuffered output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install system dependencies (for faiss-cpu)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# --------------------------------------------------
# Dependencies layer (cached unless requirements change)
# --------------------------------------------------
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# --------------------------------------------------
# Application code
# --------------------------------------------------
COPY . .

# Default port (overridden by $PORT on cloud platforms)
ENV PORT=8000

EXPOSE ${PORT}

# Health check
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT}/health')" || exit 1

# Run with uvicorn
CMD ["sh", "-c", "uvicorn agentx.main:app --host 0.0.0.0 --port ${PORT}"]
