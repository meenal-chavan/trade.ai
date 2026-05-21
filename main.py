"""
FastAPI serving layer.
POST /predict  — classify a filing by URL or uploaded PDF
GET  /health   — liveness check
"""

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from src.pipeline.predict import PredictionPipeline

logger = logging.getLogger(__name__)

_pipeline: Optional[PredictionPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    logger.info("Loading prediction pipeline...")
    _pipeline = PredictionPipeline()
    # Warm up the model (loads classifier + SHAP explainer)
    try:
        _ = _pipeline.classifier
        logger.info("Pipeline ready.")
    except Exception as e:
        logger.warning("Model not yet trained — pipeline started in degraded mode: %s", e)
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Earnings Signal Classifier",
    description="Classifies SEC earnings filings as BUY / SELL / HOLD with SHAP explanations.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class PredictUrlRequest(BaseModel):
    ticker: str
    filing_url: str
    filing_date: str  # YYYY-MM-DD


class PredictTextRequest(BaseModel):
    ticker: str
    text: str
    filing_date: str  # YYYY-MM-DD


class SignalResponse(BaseModel):
    signal: str
    confidence: float
    probabilities: dict[str, float]
    shap_explanation: dict
    ticker: str
    filing_date: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict/url", response_model=SignalResponse)
def predict_from_url(req: PredictUrlRequest):
    """Classify a filing fetched from a public URL (SEC EDGAR, etc.)."""
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized.")
    try:
        result = _pipeline.predict_from_url(req.filing_url, req.ticker, req.filing_date)
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e))
    return result


@app.post("/predict/text", response_model=SignalResponse)
def predict_from_text(req: PredictTextRequest):
    """Classify from raw pre-extracted text."""
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized.")
    try:
        result = _pipeline.predict_from_text(req.text, req.ticker, req.filing_date)
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e))
    return result


@app.post("/predict/upload", response_model=SignalResponse)
async def predict_from_upload(
    ticker: str = Form(...),
    filing_date: str = Form(...),
    file: UploadFile = File(...),
):
    """Classify an uploaded PDF or HTML filing."""
    import tempfile
    from pathlib import Path

    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized.")

    suffix = Path(file.filename).suffix if file.filename else ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        result = _pipeline.predict_from_file(tmp_path, ticker, filing_date)
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return result


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
