"""
Cyberbullying Detection API
============================
POST /v1/detect   → analyse text and return label + severity + probabilities
GET  /v1/health   → health check
GET  /docs        → interactive Swagger UI

Usage:
  uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
"""

import os, time, json, logging, re, secrets
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Optional

from cachetools import TTLCache
import torch
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pickle

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_DIR   = os.getenv('MODEL_DIR', './saved_models/hatebert_finetuned')
LE_PATH     = os.getenv('LE_PATH',   './saved_models/label_encoder.pkl')
META_PATH   = os.getenv('META_PATH', './saved_models/model_meta.json')
MAX_LEN     = int(os.getenv('MAX_LEN', 128))
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Set API_KEY env var to enable simple key auth; leave unset to allow all
API_KEY     = os.getenv('API_KEY', '')
RATE_LIMIT  = int(os.getenv('RATE_LIMIT_RPM', 60))   # requests per minute

# ── Severity mapping ──────────────────────────────────────────────────────────
# Maps label → (severity 1-5, suggested action)
SEVERITY = {
    'not_cyberbullying': (0, 'allow'),
    'age':               (2, 'warn'),
    'ethnicity':         (4, 'flag_for_review'),
    'gender':            (3, 'flag_for_review'),
    'religion':          (4, 'flag_for_review'),
    'other_cyberbullying':(3, 'flag_for_review'),
}

# ── Lifespan — replaces deprecated @app.on_event("startup"/"shutdown") ────────
# Must be defined before app = FastAPI(lifespan=...).
# ModelBundle is referenced by name; Python resolves it at call-time (server
# startup), not at definition-time, so placing this before the class is safe.
_bundle = None   # holds a ModelBundle at runtime; populated in lifespan below

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _bundle
    _bundle = ModelBundle()
    yield
    _bundle = None   # release GPU memory / file handles on shutdown

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title='Cyberbullying Detection API',
    description=(
        'Detect cyberbullying in text messages and chat content.\n\n'
        'Returns a label, confidence, severity score (0-5), and a suggested action '
        '(`allow` / `warn` / `flag_for_review` / `block`).\n\n'
        'Embed in any chatbox with a single fetch() call. See `/docs` for the full spec.'
    ),
    version='2.0.0',
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],          # Restrict to your domains in production
    allow_methods=['GET', 'POST'],
    allow_headers=['*'],
)

# ── In-memory rate limiter (TTLCache — bounded, auto-evicting) ────────────────
# Key = "{ip}:{minute_epoch}" so the counter resets each calendar minute.
# maxsize=10_000 caps memory; ttl=62 s cleans up the previous minute's bucket.
# Unlike a plain dict, IPs that never revisit are evicted automatically.
_rate_cache: TTLCache = TTLCache(maxsize=10_000, ttl=62)

def rate_limit_check(ip: str) -> None:
    bucket = f"{ip}:{int(time.time() // 60)}"
    hits = _rate_cache.get(bucket, 0)
    if hits >= RATE_LIMIT:
        raise HTTPException(status_code=429, detail='Rate limit exceeded. Retry after 60s.')
    _rate_cache[bucket] = hits + 1

# ── Model loader (singleton) ──────────────────────────────────────────────────
class ModelBundle:
    def __init__(self):
        log.info(f'Loading model from {MODEL_DIR}')
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE)
        self.model.eval()

        with open(LE_PATH, 'rb') as f:
            self.le = pickle.load(f)

        with open(META_PATH) as f:
            self.meta = json.load(f)

        log.info(f'Model ready. Labels: {self.meta["labels"]}')

    def predict(self, text: str) -> dict:
        enc = self.tokenizer(
            text, padding='max_length', truncation=True,
            max_length=MAX_LEN, return_tensors='pt'
        ).to(DEVICE)

        with torch.no_grad():
            logits = self.model(**enc).logits
            probs  = torch.softmax(logits, dim=-1).cpu().numpy()[0]

        pred_idx  = int(np.argmax(probs))
        pred_label = self.le.inverse_transform([pred_idx])[0]
        confidence = float(probs[pred_idx])

        probabilities = {
            label: round(float(p), 4)
            for label, p in zip(self.meta['labels'], probs)
        }
        severity, action = SEVERITY.get(pred_label, (3, 'flag_for_review'))

        return {
            'label':          pred_label,
            'confidence':     round(confidence, 4),
            'is_bullying':    pred_label != 'not_cyberbullying',
            'severity':       severity,
            'action':         action,
            'probabilities':  probabilities,
        }

def get_bundle() -> ModelBundle:
    if _bundle is None:
        raise HTTPException(503, 'Model not loaded yet')
    return _bundle

# ── Schemas ───────────────────────────────────────────────────────────────────
class DetectRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000,
                      example='You are so stupid and ugly')
    context: Optional[str] = Field(None, max_length=500,
                      description='Optional: conversation context (not analysed, stored for audit)')

    @validator('text')
    def strip_text(cls, v):
        return v.strip()

class DetectResponse(BaseModel):
    label:         str
    confidence:    float
    is_bullying:   bool
    severity:      int   = Field(..., description='0 = safe, 5 = extreme')
    action:        str   = Field(..., description='allow | warn | flag_for_review | block')
    probabilities: dict
    processing_ms: int

# ── Helper ────────────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = re.sub(r'http\S+|www\.\S+', '', text)
    text = re.sub(r'@\w+', '@user', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = re.sub(r'[^\w\s!?.,\'\"]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def get_client_ip(request: Request) -> str:
    forwarded = request.headers.get('X-Forwarded-For')
    return forwarded.split(',')[0].strip() if forwarded else request.client.host

# ── Auth dependency ───────────────────────────────────────────────────────────
async def verify_api_key(x_api_key: str = Header(default='')) -> None:
    if API_KEY and not secrets.compare_digest(x_api_key, API_KEY):
        raise HTTPException(401, 'Invalid or missing X-Api-Key header')

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get('/v1/health', tags=['Utility'])
async def health(bundle: ModelBundle = Depends(get_bundle)):
    return {
        'status': 'ok',
        'model':  bundle.meta.get('model_name'),
        'labels': bundle.meta.get('labels'),
        'device': str(DEVICE),
    }

@app.post('/v1/detect', response_model=DetectResponse, tags=['Detection'])
async def detect(
    req: DetectRequest,
    request: Request,
    _: None = Depends(verify_api_key),
    bundle: ModelBundle = Depends(get_bundle),
):
    ip = get_client_ip(request)
    rate_limit_check(ip)

    t0 = time.time()
    cleaned = clean_text(req.text)
    if not cleaned:
        raise HTTPException(422, 'Text is empty after cleaning')

    result = bundle.predict(cleaned)
    result['processing_ms'] = int((time.time() - t0) * 1000)

    log.info(f'[{ip}] label={result["label"]} conf={result["confidence"]:.2f} ms={result["processing_ms"]}')
    return result

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    log.error(f'Unhandled error: {exc}', exc_info=True)
    return JSONResponse(status_code=500, content={'detail': 'Internal server error'})
