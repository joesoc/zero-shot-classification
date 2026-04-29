# `main.py` – FastAPI Application

> **File:** `llm-classifier/main.py`  
> **Purpose:** Defines the HTTP API, wires up the classifier, and handles all request/response logic.

---

## Table of Contents

1. [What is FastAPI?](#1-what-is-fastapi)
2. [Imports](#2-imports)
3. [Application Bootstrap](#3-application-bootstrap)
4. [Endpoint: `POST /classify`](#4-endpoint-post-classify)
5. [Endpoint: `GET /health`](#5-endpoint-get-health)
6. [Entry Point: `__main__`](#6-entry-point-__main__)
7. [Request Lifecycle Diagram](#7-request-lifecycle-diagram)
8. [Key Python & FastAPI Concepts](#8-key-python--fastapi-concepts)

---

## 1. What is FastAPI?

**FastAPI** is a modern Python web framework for building REST APIs. Key features:

| Feature | Benefit |
|---|---|
| **Async support** | Handles many concurrent requests without blocking |
| **Automatic validation** | Pydantic validates request parameters automatically |
| **Auto-generated docs** | Visit `http://localhost:8000/docs` for interactive Swagger UI |
| **Type hints** | Function signatures double as API schema definitions |

FastAPI is built on top of **Starlette** (the web layer) and **Pydantic** (data validation).

---

## 2. Imports

```python
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import JSONResponse
from classifier import EconomicClassifier, _setup_logger
import uvicorn
import torch
import time
```

| Import | Purpose |
|---|---|
| `FastAPI` | The application class – creates the app instance |
| `UploadFile` | FastAPI type for file uploads (multipart/form-data) |
| `File` | Dependency marker that tells FastAPI to expect a file field |
| `HTTPException` | Raises HTTP error responses (400, 413, etc.) |
| `Request` | Gives access to raw request metadata (e.g. client IP) |
| `JSONResponse` | Wraps a Python dict as an HTTP JSON response |
| `EconomicClassifier` | The ML classifier class from `classifier.py` |
| `_setup_logger` | Shared logger factory from `classifier.py` |
| `uvicorn` | ASGI server that runs the FastAPI app |
| `torch` | Used in `/health` to report GPU availability |
| `time` | Used to measure request processing time |

---

## 3. Application Bootstrap

```python
log = _setup_logger("main")

app = FastAPI(title="Singapore Economic Classifier API")
classifier = EconomicClassifier()
```

### What happens at startup

1. **`_setup_logger("main")`** – creates a logger named `"main"` that writes to the same `logs/classifier.log` file as the classifier logger.

2. **`FastAPI(title=...)`** – creates the application object. The `title` appears in the auto-generated API docs at `/docs`.

3. **`EconomicClassifier()`** – this is the most expensive line:
   - Downloads/loads the DeBERTa model (~1.5 GB)
   - Fetches the hierarchy from Agentstore
   - This runs **once** when the container starts, not on every request

> **Python concept – module-level execution:** Code at the top level of a Python file (not inside a function or class) runs when the module is imported. `classifier = EconomicClassifier()` runs once at startup and the same object is reused for all requests.

> **Design pattern – Singleton-like behaviour:** Because `classifier` is a module-level variable, there is exactly one `EconomicClassifier` instance shared across all requests. This avoids reloading the model on every call.

---

## 4. Endpoint: `POST /classify`

```python
@app.post("/classify")
async def classify_document(request: Request, file: UploadFile = File(...), threshold: float = 0.25):
```

### Decorator `@app.post("/classify")`

The `@` symbol marks a **decorator**. `@app.post("/classify")` registers the function below it as the handler for `POST` requests to the `/classify` URL path.

### Function signature

| Parameter | Type | Source | Description |
|---|---|---|---|
| `request` | `Request` | FastAPI injects automatically | Raw request object (used to get client IP) |
| `file` | `UploadFile` | Multipart form field `file` | The uploaded document |
| `threshold` | `float` | Query parameter or form field | Confidence threshold (default `0.25`) |

`File(...)` – the `...` (Ellipsis) means the field is **required**. FastAPI will return a 422 error if it is missing.

### `async def` – Asynchronous function

```python
async def classify_document(...):
    content = await file.read()
```

`async def` defines a **coroutine** – a function that can be paused while waiting for I/O (like reading a file) without blocking other requests. `await file.read()` reads the uploaded file bytes asynchronously.

### Validation steps

```python
if not file.filename.endswith(('.txt', '.md', '.pdf')):
    raise HTTPException(400, detail="Only .txt, .md, .pdf supported")
```

`HTTPException(400, ...)` immediately stops processing and returns an HTTP 400 Bad Request response with the detail message as JSON.

```python
if len(text) > 2_000_000:
    raise HTTPException(413, detail="Document too large")
```

HTTP 413 = "Payload Too Large". The `_` in `2_000_000` is a Python readability feature – it is ignored by the interpreter (same as `2000000`).

### Processing

```python
predictions = classifier.classify(text, threshold=threshold)
elapsed = round(time.time() - start_time, 2)
```

`time.time()` returns the current Unix timestamp (seconds since 1970-01-01). Subtracting the start time gives elapsed seconds.

### Response

```python
return JSONResponse({
    "filename": file.filename,
    "processing_time_seconds": elapsed,
    "total_chunks": len(classifier.split_text(text)),
    "predictions": predictions
})
```

`JSONResponse` serialises the Python dict to JSON and sets the `Content-Type: application/json` header automatically.

---

## 5. Endpoint: `GET /health`

```python
@app.get("/health")
def health():
    log.debug("GET /health")
    return {
        "status": "healthy",
        "gpu": torch.cuda.is_available(),
        "model": "deberta-v3-large-zeroshot",
        "hierarchy_top_categories": list(classifier.hierarchy.keys()),
    }
```

Note: this is a regular `def` (not `async def`) because it does no I/O – it just reads in-memory data.

FastAPI automatically converts the returned dict to a JSON response.

**Used by:**
- Docker's `HEALTHCHECK` instruction (polls every 30 seconds)
- Monitoring tools
- Manual verification after deployment

---

## 6. Entry Point: `__main__`

```python
if __name__ == "__main__":
    log.info("Starting uvicorn on 0.0.0.0:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000, workers=1)
```

### `if __name__ == "__main__"`

This is a Python idiom. When Python runs a file directly (`python main.py`), it sets `__name__` to `"__main__"`. When the file is *imported* by another module, `__name__` is the module name instead.

This guard ensures `uvicorn.run(...)` only executes when the file is run directly, not when it is imported.

### `uvicorn.run(...)`

| Argument | Value | Meaning |
|---|---|---|
| `app` | The FastAPI instance | The ASGI application to serve |
| `host="0.0.0.0"` | All network interfaces | Accepts connections from outside the container |
| `port=8000` | Port 8000 | Matches the `EXPOSE 8000` in the Dockerfile |
| `workers=1` | Single worker | One process (the model is too large to duplicate) |

> **Note:** In the Docker container, `CMD ["python", "main.py"]` triggers this block.

---

## 7. Request Lifecycle Diagram

```
Client
  │
  │  POST /classify  (multipart/form-data)
  ▼
FastAPI router
  │
  ├─ Validate file extension (.txt/.md/.pdf)
  ├─ Read file bytes (async)
  ├─ Decode UTF-8
  ├─ Check size limit (2MB)
  │
  ▼
EconomicClassifier.classify(text, threshold)
  │
  ├─ split_text()  → chunks
  └─ _classify_level() [recursive]
       ├─ Level 1: score against top-level categories
       ├─ Level 2: recurse into children of passing categories
       └─ Level N: until leaf nodes or no passing categories
  │
  ▼
Sort results by score, truncate to 50
  │
  ▼
JSONResponse → Client
```

---

## 8. Key Python & FastAPI Concepts

| Concept | Where used | Explanation |
|---|---|---|
| **Decorator** | `@app.post("/classify")` | Registers a function as a route handler |
| **`async def`** | `classify_document` | Non-blocking coroutine for I/O operations |
| **`await`** | `await file.read()` | Pauses the coroutine until the file is read |
| **`HTTPException`** | Validation checks | Immediately returns an HTTP error response |
| **`if __name__ == "__main__"`** | Entry point guard | Prevents server from starting on import |
| **Module-level singleton** | `classifier = EconomicClassifier()` | One shared instance for all requests |
| **Type hints** | All function parameters | FastAPI uses these to validate and document the API |
| **`File(...)`** | `file` parameter | `...` = required field (Ellipsis literal) |
| **Numeric literal `_`** | `2_000_000` | Underscore as thousands separator for readability |
| **`time.time()`** | Elapsed time | Unix timestamp for measuring duration |
