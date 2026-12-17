"""FastAPI wrapper (install: pip install fastapi uvicorn python-multipart soundfile). UNTESTED in the build
environment (FastAPI is not installed there); Service.handle(), which does all the work, is tested.

    TAJWEED_JUDGE=stage3_out/judge.json uvicorn tajweed_eval.service.app:app --workers 1

One process per GPU: model calls are serialised by a semaphore, CPU work runs in the thread pool."""
from __future__ import annotations

import asyncio
import io
import os

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from .core import SCHEMA_VERSION, Service

app = FastAPI(title="tajweed_eval", version=SCHEMA_VERSION)
service = Service(os.environ.get("TAJWEED_JUDGE"), cache_dir=os.environ.get("TAJWEED_CACHE"))
_gpu = asyncio.Semaphore(int(os.environ.get("TAJWEED_GPU_SLOTS", "1")))


def _decode(data: bytes):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    w, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    w = w.mean(1) if w.ndim > 1 else w
    return (resample_poly(w, 16000, sr) if sr != 16000 else w).astype(np.float32)


@app.get("/v1/health")
def health():
    j = service.judge()
    return {"ok": True, "schema": SCHEMA_VERSION, "judge": None if j is None else j.info.get("version"),
            "rules_version": None if j is None else j.info.get("rules_version")}


@app.post("/v1/assess")
async def assess_endpoint(audio: UploadFile = File(...), sura: int = Form(...), aya: int = Form(...),
                          first_word: int | None = Form(None), last_word: int | None = Form(None),
                          age: float | None = Form(None), mode: str = Form("standard")):
    try:
        wave = await run_in_threadpool(_decode, await audio.read())
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"cannot decode audio: {e}") from e
    passage = (sura, aya) if first_word is None else (sura, aya, first_word, last_word)
    async with _gpu:
        try:
            return await run_in_threadpool(service.handle, wave, passage, age, mode)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
