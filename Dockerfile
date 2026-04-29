# Use official PyTorch image with CUDA for GPU support
# torch 2.5.1 requires CUDA 12.4; adjust tag if needed
FROM pytorch/pytorch:2.5.0-cuda12.4-cudnn9-runtime

# Set working directory
WORKDIR /app

# Install system deps if needed (e.g., for PDF? but no pypdf)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy and install the Agentstore SSL certificate
COPY ssl/agentstore.crt /usr/local/share/ca-certificates/agentstore.crt
RUN update-ca-certificates

# Copy requirements first for caching
COPY requirements.txt .

# Upgrade pip and install Python deps
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Expose port
EXPOSE 8000

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the app
CMD ["python", "main.py"]