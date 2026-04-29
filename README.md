# LLM Classifier

A containerised REST API that classifies text documents against a multi-tier economic taxonomy using a **zero-shot NLP model** (DeBERTa v3). No labelled training data is required — the model can assign categories it has never explicitly been trained on.

---

## Features

- **Zero-shot classification** — uses `MoritzLaurer/deberta-v3-large-zeroshot-v1.1-all-33` via HuggingFace Transformers
- **Dynamic hierarchy** — category tree is fetched live from an Agentstore API, with a local XML fallback
- **Recursive multi-tier scoring** — drills down through Tier 1 → Tier 2 → Tier N automatically
- **GPU accelerated** — runs on CUDA if available, falls back to CPU gracefully
- **Persistent logging** — structured log file written to `logs/classifier.log` on the host
- **Fully containerised** — single `docker compose up` command to run

---

## Quick Start

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) + [Docker Compose](https://docs.docker.com/compose/)
- NVIDIA GPU + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) *(optional — CPU fallback available)*

### 1. Clone / copy the project

```bash
cd llm-classifier
```

### 2. Add the SSL certificate

Place the Agentstore TLS certificate at:

```
ssl/agentstore.crt
```

> ⚠️ The `ssl/` directory is excluded from both `.gitignore` and `.dockerignore`. Never commit certificates to version control.

### 3. Start the service

```bash
docker compose up --build -d
```

The first run downloads the DeBERTa model (~1.5 GB) and caches it in a Docker named volume. Subsequent starts are fast.

### 4. Verify it is running

```bash
curl http://localhost:8000/health
```

Expected response:

```json
{
  "status": "healthy",
  "gpu": true,
  "model": "deberta-v3-large-zeroshot",
  "hierarchy_top_categories": ["Economic Policies And Strategies", "Government Agency", ...]
}
```

---

## API

### `POST /classify`

Classify a document against the economic taxonomy.

```bash
curl -X POST http://localhost:8000/classify \
  -F "file=@documents/example.txt" \
  -F "threshold=0.25"
```

**Response:**

```json
{
  "filename": "example.txt",
  "processing_time_seconds": 1.51,
  "total_chunks": 3,
  "predictions": [
    {
      "path": "Economic Policies And Strategies > Future Economic Policies And Strategies",
      "score": 0.9975,
      "leaf": false
    },
    {
      "path": "Government Agency > Monetary Authority of Singapore > Monetary Policy",
      "score": 0.7254,
      "leaf": true
    }
  ]
}
```

| Field | Description |
|---|---|
| `path` | Full category breadcrumb (Tier1 > Tier2 > ...) |
| `score` | Confidence score between 0.0 and 1.0 |
| `leaf` | `true` if this is the deepest matching category |

**Supported file types:** `.txt`, `.md`, `.pdf`  
**Size limit:** 2 MB

### `GET /health`

Returns service status, GPU availability, and loaded top-level categories.

---

## Project Structure

```
llm-classifier/
├── main.py                  # FastAPI application & HTTP endpoints
├── classifier.py            # EconomicClassifier class (ML logic)
├── requirements.txt         # Python dependencies
├── Dockerfile               # Container build instructions
├── docker-compose.yml       # Service orchestration
├── .dockerignore            # Files excluded from Docker build context
├── .gitignore               # Files excluded from version control
│
├── ssl/                     # TLS certificates (git-ignored)
│   └── agentstore.crt
│
├── idx/
│   └── agentstore.xml       # Local hierarchy fallback
│
├── documents/               # Sample documents for testing
│
├── logs/                    # Runtime log files (host-mounted)
│   └── classifier.log
│
└── code_documentation/      # Educational code documentation
    ├── README.md
    ├── classifier_py.md
    ├── main_py.md
    ├── docker.md
    └── oop_concepts.md
```

---

## Configuration

All configuration is via environment variables (set in `docker-compose.yml` or passed at runtime):

| Variable | Default | Description |
|---|---|---|
| `LOG_DIR` | `./logs` | Directory for log files |
| `AGENTSTORE_SSL_CERT` | Auto-detected | Path to the Agentstore TLS certificate |
| `AGENTSTORE_LOCAL_XML` | `./idx/agentstore.xml` | Local hierarchy XML fallback |
| `NVIDIA_VISIBLE_DEVICES` | `all` | GPUs visible inside the container |

---

## Logs

Logs are written to `logs/classifier.log` on the host (via Docker bind mount) and also streamed to stdout.

```bash
# Follow the log file on the host
tail -f logs/classifier.log

# Or via Docker
docker logs -f llm-classifier-llm-classifier-1
```

Log format:
```
2026-04-29T05:52:56  INFO      classifier  Hierarchy loaded: 4 top-level categories.
2026-04-29T05:54:33  INFO      main        POST /classify  file=example.txt  threshold=0.25  client=172.19.0.1
2026-04-29T05:54:34  INFO      classifier  Classification complete: 7 results above threshold.
```

Logs rotate daily and are retained for 14 days.

---

## Development

### Run without Docker (local Python)

```bash
pip install -r requirements.txt
python main.py
```

### Rebuild the Docker image

```bash
docker compose build --no-cache
```

### Open a shell inside the running container

```bash
docker exec -it llm-classifier-llm-classifier-1 bash
```

---

## Documentation

Detailed educational documentation covering the Python class design, OOP concepts, FastAPI patterns, and Docker configuration is available in [`code_documentation/`](code_documentation/README.md).

---

## Tech Stack

| Component | Technology |
|---|---|
| Web framework | [FastAPI](https://fastapi.tiangolo.com/) |
| ASGI server | [Uvicorn](https://www.uvicorn.org/) |
| NLP model | [DeBERTa v3 (HuggingFace)](https://huggingface.co/MoritzLaurer/deberta-v3-large-zeroshot-v1.1-all-33) |
| ML framework | [PyTorch](https://pytorch.org/) |
| Text splitting | [LangChain Text Splitters](https://python.langchain.com/docs/modules/data_connection/document_transformers/) |
| Container runtime | [Docker](https://www.docker.com/) + NVIDIA Container Toolkit |
