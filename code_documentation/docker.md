# Docker & Containerisation

> **Files:** `Dockerfile`, `docker-compose.yml`  
> **Purpose:** Package the application and all its dependencies into a portable, reproducible container.

---

## Table of Contents

1. [Why Docker?](#1-why-docker)
2. [Dockerfile – Line by Line](#2-dockerfile--line-by-line)
3. [docker-compose.yml – Line by Line](#3-docker-composeyml--line-by-line)
4. [SSL Certificate Handling](#4-ssl-certificate-handling)
5. [Volume Mounts](#5-volume-mounts)
6. [GPU Support](#6-gpu-support)
7. [Networking](#7-networking)
8. [Health Check](#8-health-check)
9. [Build & Run Reference](#9-build--run-reference)
10. [Key Docker Concepts](#10-key-docker-concepts)

---

## 1. Why Docker?

Without Docker, running this application requires:
- The correct Python version
- CUDA drivers matching the PyTorch version
- All pip packages installed globally
- The SSL certificate trusted by the OS

Docker solves this by bundling **everything** into a single image that runs identically on any machine with Docker installed.

---

## 2. Dockerfile – Line by Line

```dockerfile
# Use official PyTorch image with CUDA for GPU support
FROM pytorch/pytorch:2.5.0-cuda12.4-cudnn9-runtime
```

### `FROM` – Base Image

Every Dockerfile starts with a base image. Instead of starting from scratch, we inherit from `pytorch/pytorch` which already has:
- Ubuntu Linux
- Python 3.11
- PyTorch 2.5.0
- CUDA 12.4 runtime libraries
- cuDNN 9 (GPU acceleration for neural networks)

This saves hundreds of lines of setup and ensures the correct CUDA/PyTorch version pairing.

---

```dockerfile
WORKDIR /app
```

### `WORKDIR` – Working Directory

Sets the default directory for all subsequent commands (`RUN`, `COPY`, `CMD`). If `/app` doesn't exist, Docker creates it. All relative paths in the Dockerfile are now relative to `/app`.

---

```dockerfile
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*
```

### `RUN` – Execute a Shell Command

`RUN` executes a command during the **build** phase and commits the result as a new image layer.

| Package | Why needed |
|---|---|
| `gcc`, `g++` | C/C++ compilers required by some Python packages that compile native extensions |
| `ca-certificates` | System CA certificate store – needed for `update-ca-certificates` |

**`--no-install-recommends`** – skips optional packages, keeping the image smaller.

**`&& rm -rf /var/lib/apt/lists/*`** – deletes the apt package index after installation. This is a best practice that reduces image size (the index is not needed at runtime).

**Why chain commands with `&&`?**  
Each `RUN` instruction creates a new image layer. Chaining with `&&` keeps related operations in one layer, reducing the total number of layers and image size.

---

```dockerfile
COPY ssl/agentstore.crt /usr/local/share/ca-certificates/agentstore.crt
RUN update-ca-certificates
```

### SSL Certificate Installation

`COPY` copies a file from the **build context** (your local machine) into the image.

`update-ca-certificates` reads all `.crt` files in `/usr/local/share/ca-certificates/` and adds them to the system's trusted CA bundle at `/etc/ssl/certs/ca-certificates.crt`.

After this step, any HTTPS request made by Python's `requests` library (or `curl`) will trust the Agentstore certificate.

> **Why do this at build time?** The certificate is baked into the image, so every container started from this image automatically trusts Agentstore – no manual setup needed.

---

```dockerfile
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt
```

### Dependency Installation – Layer Caching Strategy

Notice that `requirements.txt` is copied **before** the application code. This is intentional.

**Docker layer caching:** Docker caches each layer. If a layer's inputs haven't changed, Docker reuses the cached layer instead of re-running the command.

```
Layer 1: FROM pytorch/pytorch  ← rarely changes
Layer 2: apt-get install       ← rarely changes
Layer 3: COPY ssl cert         ← rarely changes
Layer 4: COPY requirements.txt ← changes only when deps change
Layer 5: pip install           ← only re-runs if requirements.txt changed ✓
Layer 6: COPY . .              ← changes on every code edit
```

If you put `COPY . .` before `pip install`, every code change would invalidate the pip cache and force a full reinstall (~5 minutes). This ordering makes rebuilds fast.

**`--no-cache-dir`** – tells pip not to cache downloaded packages inside the image (saves space).

---

```dockerfile
COPY . .
```

Copies all remaining files from the build context into `/app`. This includes `main.py`, `classifier.py`, `idx/`, `ssl/`, `documents/`, etc.

---

```dockerfile
EXPOSE 8000
```

### `EXPOSE` – Document the Port

`EXPOSE` is documentation only – it does not actually publish the port. It tells Docker (and humans reading the Dockerfile) that the container listens on port 8000. The actual port mapping is done in `docker-compose.yml`.

---

```dockerfile
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1
```

### `HEALTHCHECK`

Docker periodically runs this command inside the container to check if the service is healthy.

| Option | Value | Meaning |
|---|---|---|
| `--interval=30s` | 30 seconds | How often to run the check |
| `--timeout=10s` | 10 seconds | How long to wait for a response |
| `--start-period=60s` | 60 seconds | Grace period after startup (model loading takes time) |
| `--retries=3` | 3 | Mark unhealthy after 3 consecutive failures |

`curl -f` returns exit code 1 if the HTTP response is not 2xx, which Docker interprets as unhealthy.

---

```dockerfile
CMD ["python", "main.py"]
```

### `CMD` – Default Command

`CMD` specifies the command to run when the container starts. Using the JSON array form (`["python", "main.py"]`) avoids shell interpretation and is the recommended form.

This triggers `python main.py` → `if __name__ == "__main__"` → `uvicorn.run(...)`.

---

## 3. docker-compose.yml – Line by Line

```yaml
version: '3.8'
```

Specifies the Compose file format version. Note: this attribute is now obsolete in modern Docker Compose but harmless.

---

```yaml
services:
  llm-classifier:
    build: .
```

### `build: .`

Tells Compose to build the image from the `Dockerfile` in the current directory (`.`). The built image is named `llm-classifier-llm-classifier`.

---

```yaml
    ports:
      - "8000:8000"
```

### Port Mapping

Format: `"HOST_PORT:CONTAINER_PORT"`

Maps port 8000 on the host machine to port 8000 inside the container. Without this, the container's port is not accessible from outside.

---

```yaml
    extra_hosts:
      - "agentstore.idoldemos.net:52.15.48.39"
```

### `extra_hosts`

Adds a custom entry to the container's `/etc/hosts` file. This resolves `agentstore.idoldemos.net` to the IP `52.15.48.39` without needing DNS. Useful when the DNS record is not publicly available or you want to pin to a specific IP.

---

```yaml
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

### GPU Reservation

Requests access to 1 NVIDIA GPU. Requires the **NVIDIA Container Toolkit** to be installed on the host. Without it, the container falls back to CPU (the code handles this gracefully via `torch.cuda.is_available()`).

---

```yaml
    volumes:
      - hf_cache:/root/.cache/huggingface
      - ./documents:/app/documents:ro
      - ./logs:/app/logs
```

### Volume Mounts (see §5 for details)

---

```yaml
    environment:
      - NVIDIA_VISIBLE_DEVICES=all
```

Passes the environment variable into the container. `NVIDIA_VISIBLE_DEVICES=all` tells the NVIDIA runtime to expose all GPUs.

---

```yaml
    restart: unless-stopped
```

Automatically restarts the container if it crashes, unless it was explicitly stopped with `docker compose down`.

---

```yaml
volumes:
  hf_cache:
```

Declares a **named volume** managed by Docker. Named volumes persist across container restarts and are stored in Docker's internal storage area.

---

## 4. SSL Certificate Handling

```
Host filesystem          Docker build context       Container filesystem
ssl/agentstore.crt  →   COPY ssl/agentstore.crt  →  /usr/local/share/ca-certificates/agentstore.crt
                                                      ↓
                                                   update-ca-certificates
                                                      ↓
                                                   /etc/ssl/certs/ca-certificates.crt  (trusted)
```

The Python `requests` library uses the system CA bundle by default. By installing the cert at build time, all HTTPS calls to Agentstore are verified without any code changes.

The `SSL_CERT_PATH` logic in `classifier.py` also points directly to the cert file as an explicit `verify=` argument, providing a double layer of assurance.

---

## 5. Volume Mounts

| Mount | Type | Direction | Purpose |
|---|---|---|---|
| `hf_cache:/root/.cache/huggingface` | Named volume | Read/Write | Persists the downloaded HuggingFace model across container restarts. Without this, the ~1.5 GB model would be re-downloaded every time. |
| `./documents:/app/documents:ro` | Bind mount | Read-only | Makes the sample documents available inside the container for testing. `:ro` = read-only (container cannot modify them). |
| `./logs:/app/logs` | Bind mount | Read/Write | Log files written inside the container appear on the host at `llm-classifier/logs/`. This is how you access logs without `docker exec`. |

### Bind mount vs Named volume

| | Bind mount | Named volume |
|---|---|---|
| **Location** | Specific path on host | Docker-managed storage |
| **Use case** | Sharing files with host | Persisting data between restarts |
| **Example** | `./logs:/app/logs` | `hf_cache:/root/.cache/huggingface` |

---

## 6. GPU Support

```
Host: NVIDIA GPU + NVIDIA Container Toolkit
         ↓
docker-compose.yml: deploy.resources.reservations.devices
         ↓
Container: /dev/nvidia0 device visible
         ↓
PyTorch: torch.cuda.is_available() → True
         ↓
classifier.py: self.device = 0  (GPU)
```

If no GPU is available, `torch.cuda.is_available()` returns `False` and `self.device = -1` (CPU). The application works on CPU but is significantly slower.

---

## 7. Networking

```
Host machine
  └── port 8000 (published)
        └── Docker bridge network
              └── llm-classifier container
                    └── port 8000 (uvicorn)
```

Docker creates a private bridge network for the compose project. The `ports` mapping punches a hole from the host into this network.

The `extra_hosts` entry modifies `/etc/hosts` inside the container only – it does not affect the host machine's DNS.

---

## 8. Health Check

```
Docker daemon
  │
  │  every 30s: curl -f http://localhost:8000/health
  ▼
Container
  │
  ├── healthy   → status = "healthy"
  └── unhealthy → Docker marks container unhealthy
                  (restart policy may restart it)
```

`docker ps` shows the health status:
```
CONTAINER ID   IMAGE     STATUS                    PORTS
abc123         ...       Up 5 minutes (healthy)    0.0.0.0:8000->8000/tcp
```

---

## 9. Build & Run Reference

```bash
# Build and start in detached mode
docker compose up --build -d

# View logs
docker compose logs -f

# Stop and remove containers
docker compose down

# Stop, remove containers AND volumes (deletes cached model!)
docker compose down -v

# Rebuild without cache
docker compose build --no-cache

# Open a shell inside the running container
docker exec -it llm-classifier-llm-classifier-1 bash

# Check container health
docker inspect --format='{{.State.Health.Status}}' llm-classifier-llm-classifier-1
```

---

## 10. Key Docker Concepts

| Concept | Explanation |
|---|---|
| **Image** | A read-only snapshot of a filesystem + metadata. Built from a Dockerfile. |
| **Container** | A running instance of an image. Isolated process with its own filesystem. |
| **Layer** | Each `RUN`/`COPY`/`ADD` instruction adds a layer. Layers are cached and shared. |
| **Build context** | The directory sent to the Docker daemon when building. Usually `.` (current dir). |
| **Named volume** | Docker-managed persistent storage. Survives `docker compose down`. |
| **Bind mount** | Maps a host directory into the container. Changes are visible on both sides. |
| **`EXPOSE`** | Documents which port the container listens on. Does not publish the port. |
| **`CMD`** | Default command when the container starts. Can be overridden at runtime. |
| **`HEALTHCHECK`** | Periodic command Docker runs to determine if the container is healthy. |
| **`restart: unless-stopped`** | Auto-restart policy – restarts on crash but not on manual stop. |
