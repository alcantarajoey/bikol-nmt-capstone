
import os
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional
 
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
 
from bikol_nmt import db
from bikol_nmt.common import (DEFAULT_BASE_MODEL, LANGS, find_verified_translation,
                              is_supported_source, norm_key)
 
LangCode = Literal["eng_Latn", "bcl_North", "bcl_South"]
MAX_CHARS = 1000
CACHE_SIZE = 256
NO_TRANSLATION = "No translation found"
STATIC_DIR = Path(__file__).parent / "static"
_lock = threading.Lock()
state = {}
 
 
@asynccontextmanager
async def lifespan(app: FastAPI):
    state["cache"] = OrderedDict()
    if os.environ.get("MOCK_MODE") == "1":
        from bikol_nmt.translator import MockTranslator
        state["translator"] = MockTranslator()
    else:
        from bikol_nmt.translator import Translator
        adapter = os.environ.get("ADAPTER_DIR", "outputs/run1/adapter")
        state["translator"] = Translator(os.environ.get("BASE_MODEL", DEFAULT_BASE_MODEL), adapter_dir=adapter)
        # Warm the loaded model so its initialization cost is not charged to the first user request.
        state["translator"].translate(["Hello."], "eng_Latn", "bcl_North", num_beams=1)
    yield
    state.clear()
 
 
app = FastAPI(title="Bikol NMT API", version="1.0.0", lifespan=lifespan)
 
 
class TranslateRequest(BaseModel):
    source_text: str = Field(min_length=1, max_length=MAX_CHARS)
    source_lang: LangCode
    target_lang: LangCode
 
 
class FeedbackRequest(BaseModel):
    source_text: str = Field(min_length=1, max_length=MAX_CHARS)
    source_lang: LangCode
    target_lang: LangCode
    model_output: str = Field(max_length=2000)
    suggested_correction: Optional[str] = Field(default=None, max_length=2000)
    comment: Optional[str] = Field(default=None, max_length=1000)
    confidence_score: Optional[float] = None
 
 
def error(status_code, message):
    return JSONResponse(status_code=status_code, content={"status": "error", "message": message})
 
 
def _answer(text, confidence, started, **flags):
    """Build the success payload; latency covers the whole request, not only the model call."""
    body = {"status": "success", "translated_text": text, "confidence_score": round(confidence, 2),
            "inference_latency_ms": int((time.perf_counter() - started) * 1000),
            "translation_available": text != NO_TRANSLATION}
    body.update(flags)
    return body
 
 
@app.post("/api/v1/translate")
def translate(req: TranslateRequest):
    text = req.source_text.strip()
    if not text:
        return error(400, "source_text is empty")
    if req.source_lang == req.target_lang:
        return error(400, "source_lang and target_lang must differ")
    started = time.perf_counter()
 
    # Prefer saved corrections and exact corpus pairs before using model inference.
    saved = db.get_latest_correction(text, req.source_lang, req.target_lang)
    if saved:
        return _answer(saved, 1.0, started, used_saved_correction=True)
 
    verified = find_verified_translation(text, req.source_lang, req.target_lang)
    if verified:
        return _answer(verified, 1.0, started, used_verified_corpus=True)
 
    key = (norm_key(text), req.source_lang, req.target_lang)
    cache = state["cache"]
    if key in cache:
        cache.move_to_end(key)
        hit = cache[key]
        return _answer(hit["text"], hit["confidence"], started, used_translation_cache=True)
 
    if os.environ.get("STRICT_MODE", "1") == "1" and not is_supported_source(text, req.source_lang):
        return _answer(NO_TRANSLATION, 0.0, started)
 
    num_beams = int(os.environ.get("NUM_BEAMS", "4"))
    with _lock:
        res = state["translator"].translate([text], req.source_lang, req.target_lang,
                                            num_beams=num_beams, batch_size=1)[0]
    cache[key] = {"text": res["text"], "confidence": res["confidence"]}
    if len(cache) > CACHE_SIZE:
        cache.popitem(last=False)
    return _answer(res["text"], res["confidence"], started)
 
 
@app.post("/api/v1/feedback")
def feedback(req: FeedbackRequest):
    fid = db.add_feedback(**req.model_dump())
    return {"status": "success", "feedback_id": fid}
 
 
@app.get("/api/v1/languages")
def languages():
    return {"languages": [{"code": c, "name": v["name"]} for c, v in LANGS.items()]}
 
 
@app.get("/api/v1/health")
def health():
    return {"status": "ok", "model_mode": getattr(state.get("translator"), "mode", "not loaded")}
 
 
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
 
 
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")
