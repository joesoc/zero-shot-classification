# main.py
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import JSONResponse
from classifier import EconomicClassifier, _setup_logger
import uvicorn
import torch
import time

log = _setup_logger("main")

app = FastAPI(title="Singapore Economic Classifier API")
classifier = EconomicClassifier()

@app.post("/classify")
async def classify_document(request: Request, file: UploadFile = File(...), threshold: float = 0.25):
    start_time = time.time()
    client = request.client.host if request.client else "unknown"
    log.info("POST /classify  file=%s  threshold=%.2f  client=%s", file.filename, threshold, client)

    if not file.filename.endswith(('.txt', '.md', '.pdf')):
        log.warning("Rejected unsupported file type: %s", file.filename)
        raise HTTPException(400, detail="Only .txt, .md, .pdf supported")

    content = await file.read()
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        text = content.decode("utf-8", errors="ignore")

    if len(text) > 2_000_000:   # ~2M characters safety
        log.warning("Rejected oversized document: %s (%d chars)", file.filename, len(text))
        raise HTTPException(413, detail="Document too large")

    predictions = classifier.classify(text, threshold=threshold)
    elapsed = round(time.time() - start_time, 2)

    log.info(
        "Completed /classify  file=%s  predictions=%d  elapsed=%.2fs",
        file.filename, len(predictions), elapsed,
    )

    return JSONResponse({
        "filename": file.filename,
        "processing_time_seconds": elapsed,
        "total_chunks": len(classifier.split_text(text)),
        "predictions": predictions
    })

@app.get("/health")
def health():
    log.debug("GET /health")
    return {
        "status": "healthy",
        "gpu": torch.cuda.is_available(),
        "model": "deberta-v3-large-zeroshot",
        "hierarchy_top_categories": list(classifier.hierarchy.keys()),
    }

if __name__ == "__main__":
    log.info("Starting uvicorn on 0.0.0.0:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000, workers=1)
