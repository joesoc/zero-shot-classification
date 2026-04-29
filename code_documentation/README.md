# LLM Classifier – Project Documentation

> **Educational reference** – this document explains the overall project, how the pieces fit together, and how to run it.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Repository Layout](#2-repository-layout)
3. [Architecture Diagram](#3-architecture-diagram)
4. [How It Works – End-to-End Flow](#4-how-it-works--end-to-end-flow)
5. [Running the Application](#5-running-the-application)
6. [Environment Variables](#6-environment-variables)
7. [API Reference](#7-api-reference)
8. [Further Reading](#8-further-reading)

---

## 1. Project Overview

The **LLM Classifier** is a REST API service that classifies text documents against a multi-tier economic taxonomy.  
It uses a **zero-shot NLP model** (DeBERTa v3) so it can assign categories *without* needing labelled training data for each new category.

The taxonomy (hierarchy of categories) is fetched live from an **Agentstore** service over HTTPS, with a local XML file as a fallback.

---

## 2. Repository Layout

```
llm-classifier/
├── main.py                  # FastAPI application entry-point
├── classifier.py            # Core ML logic – EconomicClassifier class
├── requirements.txt         # Python dependencies
├── Dockerfile               # Container build instructions
├── docker-compose.yml       # Multi-container orchestration
│
├── ssl/
│   └── agentstore.crt       # TLS certificate for Agentstore HTTPS
│
├── idx/
│   └── agentstore.xml       # Local fallback hierarchy (XML)
│
├── documents/               # Sample documents for testing
│   └── *.txt
│
├── logs/                    # Log files (mounted from container)
│   └── classifier.log
│
└── code_documentation/      # ← You are here
    ├── README.md
    ├── classifier_py.md
    ├── main_py.md
    ├── docker.md
    └── oop_concepts.md
```

---

## 3. Architecture Diagram

```
┌─────────────────────────────────────────────────────────┐
│                    Docker Container                      │
│                                                         │
│  ┌──────────────┐   HTTP POST    ┌───────────────────┐  │
│  │   Client     │ ─────────────► │  FastAPI (main.py)│  │
│  │ (curl/browser│ ◄───────────── │  port 8000        │  │
│  └──────────────┘   JSON result  └────────┬──────────┘  │
│                                           │             │
│                                           ▼             │
│                              ┌────────────────────────┐ │
│                              │  EconomicClassifier    │ │
│                              │  (classifier.py)       │ │
│                              │                        │ │
│                              │  ┌──────────────────┐  │ │
│                              │  │ DeBERTa v3 model │  │ │
│                              │  │ (HuggingFace)    │  │ │
│                              │  └──────────────────┘  │ │
│                              └────────────┬───────────┘ │
│                                           │             │
│                              ┌────────────▼───────────┐ │
│                              │  Hierarchy Source      │ │
│                              │  1. Agentstore API     │ │
│                              │  2. Local XML fallback │ │
│                              └────────────────────────┘ │
│                                                         │
│  ┌──────────────────────────────────────────────────┐   │
│  │  /app/logs/classifier.log  (mounted to host)     │   │
│  └──────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

---

## 4. How It Works – End-to-End Flow

### Step 1 – Container starts
Docker builds the image, installs the SSL certificate system-wide, installs Python dependencies, and starts `main.py`.

### Step 2 – Model loading
`EconomicClassifier.__init__()` loads the DeBERTa zero-shot model onto the GPU (or CPU if no GPU is available).

### Step 3 – Hierarchy loading
The classifier fetches the category tree from the Agentstore HTTPS API.  
If the API is unreachable, it falls back to `idx/agentstore.xml`.

### Step 4 – Document classification request
A client sends a `POST /classify` request with a `.txt`, `.md`, or `.pdf` file.

### Step 5 – Text chunking
The document is split into overlapping chunks (~1200 characters each) so the model can handle long documents.

### Step 6 – Recursive zero-shot classification
The classifier walks the hierarchy tree level by level:
- At each level it asks the model: *"Which of these categories best describes this text?"*
- Any category scoring above the threshold (default 0.25) is kept.
- The classifier then recurses into the children of each kept category.

### Step 7 – Response
The top 50 results (sorted by confidence score) are returned as JSON.

---

## 5. Running the Application

### Prerequisites
- Docker + Docker Compose
- NVIDIA GPU + NVIDIA Container Toolkit (optional but recommended)

### Start

```bash
docker compose up --build -d
```

### Stop

```bash
docker compose down
```

### View live logs

```bash
# Container stdout
docker logs -f llm-classifier-llm-classifier-1

# Persistent log file on host
tail -f logs/classifier.log
```

### Test with a sample document

```bash
curl -X POST http://localhost:8000/classify \
  -F "file=@documents/Macroeconomic Review October 2021_ Global and Singapore Economic Outlook and Monetary Policy Assessment.txt"
```

### Health check

```bash
curl http://localhost:8000/health
```

---

## 6. Environment Variables

| Variable | Default | Description |
|---|---|---|
| `LOG_DIR` | `./logs` (relative to `classifier.py`) | Directory where log files are written |
| `AGENTSTORE_SSL_CERT` | Auto-detected | Path to the Agentstore TLS certificate |
| `AGENTSTORE_LOCAL_XML` | `./idx/agentstore.xml` | Path to the local hierarchy XML fallback |
| `NVIDIA_VISIBLE_DEVICES` | `all` | Which GPUs are visible inside the container |

---

## 7. API Reference

### `POST /classify`

Upload a document for classification.

**Request** – `multipart/form-data`

| Field | Type | Description |
|---|---|---|
| `file` | File | `.txt`, `.md`, or `.pdf` document |
| `threshold` | float (optional) | Minimum confidence score (default `0.25`) |

**Response** – JSON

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
    }
  ]
}
```

### `GET /health`

Returns service status, GPU availability, and loaded hierarchy categories.

---

## 8. Further Reading

| Topic | File |
|---|---|
| `EconomicClassifier` class deep-dive | [classifier_py.md](classifier_py.md) |
| FastAPI app & endpoints | [main_py.md](main_py.md) |
| Docker & containerisation | [docker.md](docker.md) |
| OOP design patterns used | [oop_concepts.md](oop_concepts.md) |
