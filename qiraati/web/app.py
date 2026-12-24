"""FastAPI service: the reading-aware engine behind a JSON API, and the static frontend.

    GET  /                  the app
    GET  /api/health        engine / model state
    GET  /api/readings      the assessable readings
    GET  /api/surahs        114 surahs with Kufan (Hafs, Shu'bah) and Madani (Warsh) ayah counts
    GET  /api/ayah          an ayah's text in a reading, word by word, and its ayah in the other numbering
    GET  /api/rules         the Ahkam catalog (Arabic / English names, tips) and the madd lengths per reading
    GET  /api/gate          calibration-gate state per reading (strict red needs a signed-off runs/cal_*.json)
    POST /api/assess        multipart: audio + sura + aya + reading (or auto) [+ age, gender, mode, policy]
    GET  /api/reference     expert reciter clip for an ayah (real recording) with per-word times, or a notice
    GET  /api/reference/audio   the cached reciter MP3
    GET  /api/lan           URLs (and QR codes) for opening the app from a phone on the same network

Inference runs in a worker thread (one shared model, at most QIRAATI_WORKERS assessments at a time); requests beyond
that wait their turn. Errors are JSON: 413 too large, 415 unreadable audio, 422 bad request, 503 model unavailable."""
from __future__ import annotations

import asyncio
import logging
import math
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .. import __version__, ahkam, reference, registry
from ..gate import POLICIES
from ..engine import AUTO, READINGS, WARSH, Engine, EngineError, ayah_count, canonical, display_reference, \
    hafs_for_warsh, surahs, warsh_for_hafs

log = logging.getLogger("qiraati.web")
STATIC = Path(__file__).parent / "static"
SR = 16000


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


MAX_UPLOAD_MB = _env_float("QIRAATI_MAX_UPLOAD_MB", 25)
MAX_SECONDS = _env_float("QIRAATI_MAX_SECONDS", 120)
MIN_SECONDS = 0.5
WORKERS = max(1, int(_env_float("QIRAATI_WORKERS", 1)))


def clean(x):
    """JSON-safe: numpy scalars to Python, NaN / inf to null, tuples to lists."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    return x


def decode_audio(data: bytes, filename: str = "") -> np.ndarray:
    """Uploaded bytes (WAV / FLAC / OGG / MP3 ...) -> mono float32 at 16 kHz."""
    from tajweed_eval.runner.stage2 import load_wave
    return load_wave({"bytes": data, "path": filename or "upload.wav"})


@asynccontextmanager
async def lifespan(app: FastAPI):
    eng = Engine()
    app.state.engine = eng
    app.state.refs = reference.ReferenceAligner(eng)
    app.state.slots = asyncio.Semaphore(WORKERS)
    await run_in_threadpool(surahs)              # the quran index (both numberings): built once, before serving
    if os.environ.get("QIRAATI_PRELOAD", "1") not in ("0", "false", "no"):
        eng.preload_async()
    log.info("qiraati web: backend=%s workers=%d", eng.backend, WORKERS)
    yield


app = FastAPI(title="Qiraati", version=__version__, lifespan=lifespan, docs_url="/api/docs", redoc_url=None)


def engine() -> Engine:
    return app.state.engine


@app.exception_handler(EngineError)
async def _engine_error(_, e: EngineError):
    return JSONResponse({"error": "bad_request", "detail": str(e)}, status_code=422)


# ---------------------------------------------------------------- read-only endpoints

@app.get("/api/health")
def health():
    eng = engine()
    return clean({"ok": True, "engine": eng.status(), "readings": list(READINGS),
                  "limits": {"max_upload_mb": MAX_UPLOAD_MB, "max_seconds": MAX_SECONDS, "min_seconds": MIN_SECONDS}})


@lru_cache(maxsize=1)
def _readings() -> list[dict]:
    out = []
    for name in READINGS:
        s = registry.get(name)
        out.append({"name": s.name, "riwayah": s.riwayah, "tariq": s.tariq, "qari": s.qari, "rawi": s.rawi,
                    "maturity": s.maturity, "numbering": "madani" if s.name == WARSH else "kufan",
                    "graded": s.maturity in ("calibrated", "partial"), "notes": s.notes})
    return out


def _gate_dict(name: str) -> dict:
    try:
        return engine().gate_status(name).to_dict()
    except Exception as e:                       # the gate must never take the app down: closed on any error
        log.warning("gate status for %s failed: %s", name, e)
        return {"reading": name, "status": "unverified", "verified": False, "reasons": [f"gate error: {e}"]}


@app.get("/api/readings")
def readings():
    return clean({"readings": [{**r, "gate": _gate_dict(r["name"])} for r in _readings()], "auto": AUTO,
                  "policies": list(POLICIES)})


@app.get("/api/gate")
def gate():
    return clean({"readings": {name: _gate_dict(name) for name in READINGS}, "policies": list(POLICIES)})


@app.get("/api/surahs")
def list_surahs():
    return {"surahs": surahs()}


@app.get("/api/ayah")
def ayah(sura: int = Query(..., ge=1, le=114), aya: int = Query(..., ge=1), reading: str = "hafs_shatibiyya"):
    r = canonical(reading)
    r = READINGS[0] if r == AUTO else r
    n = ayah_count(r, sura)
    if aya > n:
        raise EngineError(f"ayah {aya} is not in sura {sura} ({n} ayat in this reading's count)")
    ref = display_reference(r, sura, aya)
    other = None
    if r == WARSH:
        hk = hafs_for_warsh(sura, aya)
        other = {"numbering": "kufan", "ayat": [list(k) for k in hk]}
    else:
        w = warsh_for_hafs(sura, aya)
        other = {"numbering": "madani", "ayat": [list(w)] if w else []}
    return {"reading": r, "sura": sura, "aya": aya, "ayat_in_sura": n, "words": list(ref.words),
            "text": " ".join(ref.words), "equivalent": other}


@lru_cache(maxsize=8)
def _rules(reading: str) -> dict:
    """Core rules for every reading, plus the reading's own namespaced rules (all of them for auto)."""
    own = {"warsh_azraq": "warsh.", "shuba_shatibiyya": "shuba."}.get(reading, "\0")
    rules = [h.to_dict() for h in ahkam.CATALOG.values()
             if reading == AUTO or "." not in h.rule or h.rule.startswith(own)]
    cats = [{"key": k, "name_ar": v[0], "name_en": v[1]} for k, v in ahkam.CATEGORIES.items()]
    return {"reading": reading, "categories": cats, "rules": rules, "madd_matrix": ahkam.reading_matrix()}


@app.get("/api/rules")
def rules(reading: str = AUTO):
    return _rules(canonical(reading))


# ---------------------------------------------------------------- assessment

@app.post("/api/assess")
async def assess(audio: UploadFile = File(...), sura: int = Form(...), aya: int = Form(...),
                 reading: str = Form(AUTO), age: float | None = Form(None), gender: str = Form("m"),
                 mode: str = Form("standard"), policy: str = Form("practice"),
                 madd_scale: float | None = Form(None)):
    data = await audio.read(int(MAX_UPLOAD_MB * 1024 * 1024) + 1)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"audio is larger than {MAX_UPLOAD_MB:g} MB")
    if not data:
        raise HTTPException(422, "the audio file is empty")
    if age is not None and not 3 <= age <= 120:
        raise EngineError("age must be between 3 and 120")
    try:
        wave = await run_in_threadpool(decode_audio, data, audio.filename or "")
    except Exception as e:
        log.info("undecodable upload %r: %s", audio.filename, e)
        raise HTTPException(415, "could not read the audio: send WAV, FLAC, OGG or MP3") from None
    dur = len(wave) / SR
    if dur < MIN_SECONDS:
        raise HTTPException(422, f"the recording is too short ({dur:.1f} s)")
    if dur > MAX_SECONDS:
        raise HTTPException(413, f"the recording is {dur:.0f} s long; the limit is {MAX_SECONDS:g} s (one ayah)")
    eng = engine()
    async with app.state.slots:
        try:
            result = await run_in_threadpool(eng.assess, wave, sura, aya, reading, age=age, gender=gender, mode=mode,
                                              policy=policy, madd_scale=madd_scale)
        except EngineError:
            raise
        except (ImportError, OSError, RuntimeError) as e:
            if eng.backend != "synthetic" and eng.status()["model"] != "ready":
                log.exception("model unavailable")
                raise HTTPException(503, f"the speech model is unavailable: {eng.status().get('error') or e}") from e
            log.exception("assessment failed")
            raise HTTPException(500, "the assessment failed; see the server log") from e
    result["audio_duration_s"] = round(dur, 3)
    return JSONResponse(clean(result))


# ---------------------------------------------------------------- expert reciter replay (real recordings only)

def _ref_reading(reading: str, sura: int, aya: int) -> str:
    r = canonical(reading)
    if r == AUTO:
        raise EngineError("choose a reading for the reciter clip")
    n = ayah_count(r, sura)
    if not 1 <= aya <= n:
        raise EngineError(f"ayah {aya} is not in sura {sura} ({n} ayat in this reading's count)")
    return r


@app.get("/api/reference")
async def reference_clip(sura: int = Query(..., ge=1, le=114), aya: int = Query(..., ge=1), reading: str = Query(...),
                         align: bool = True):
    r = _ref_reading(reading, sura, aya)
    if not align:
        return clean(reference.plan(r, sura, aya))
    async with app.state.slots:                     # aligning the clip uses the shared model like an assessment
        try:
            out = await run_in_threadpool(app.state.refs.prepare, r, sura, aya)
        except OSError as e:
            p = reference.plan(r, sura, aya)
            return clean({**p, "available": False, "words": [], "notice_en": f"Reciter audio unavailable: {e}",
                          "notice_ar": "تعذّر تحميل صوت القارئ الآن."})
    return clean(out)


@app.get("/api/reference/audio")
async def reference_audio(sura: int = Query(..., ge=1, le=114), aya: int = Query(..., ge=1), reading: str = Query(...)):
    r = _ref_reading(reading, sura, aya)
    try:
        path = await run_in_threadpool(app.state.refs.audio_path, r, sura, aya)
    except LookupError as e:
        raise HTTPException(404, str(e)) from None
    except OSError as e:
        raise HTTPException(502, f"reciter audio unavailable: {e}") from None
    return FileResponse(path, media_type="audio/mpeg", headers={"Cache-Control": "public, max-age=86400"})


# ---------------------------------------------------------------- phone access on the local network

def _lan_ips() -> list[str]:
    import socket
    ips = []
    env = os.environ.get("QIRAATI_LAN_HOST", "").strip()
    if env:
        ips.append(env)
    try:                                            # the address the default route uses (no packet is sent)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ips.append(s.getsockname()[0])
    except OSError:
        pass
    if not ips:                                     # no route: the host's own names (may include virtual adapters)
        try:
            ips += [a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
        except OSError:
            pass
    out = []
    for ip in ips:
        if ip and not ip.startswith("127.") and ip not in out:
            out.append(ip)
    return out


def _qr_svg(text: str) -> str | None:
    try:
        import segno
    except ImportError:
        return None
    import io
    buf = io.BytesIO()
    segno.make(text, error="m").save(buf, kind="svg", scale=4, border=2, dark="#111", light="#fff", xmldecl=False,
                                     svgns=True)
    return buf.getvalue().decode("utf-8")


@app.get("/api/lan")
def lan(request_host: str | None = Query(None, alias="host")):
    port = int(os.environ.get("QIRAATI_PUBLIC_PORT") or os.environ.get("PORT", "8000"))
    https_port = (os.environ.get("QIRAATI_PUBLIC_HTTPS_PORT") or os.environ.get("QIRAATI_HTTPS_PORT", "")).strip()
    in_docker = Path("/.dockerenv").exists()
    ips = _lan_ips()
    if in_docker:                                   # the container's own bridge address is not reachable from a phone
        lan = os.environ.get("QIRAATI_LAN_HOST", "").strip()
        ips = [lan] if lan else []
    urls = []
    for ip in ips:
        u = {"ip": ip, "http": f"http://{ip}:{port}/"}
        if https_port:
            u["https"] = f"https://{ip}:{https_port}/"
        u["qr_svg"] = _qr_svg(u.get("https") or u["http"])
        urls.append(u)
    return {"urls": urls, "in_docker": in_docker, "https_available": bool(https_port),
            "qr_available": _qr_svg("x") is not None,
            "hint_en": "Open one of these on a phone on the same Wi-Fi. Upload works over http; the microphone needs "
                       "https (or localhost) on phones." if urls else
                       "Set QIRAATI_LAN_HOST to this computer's LAN address (ipconfig / ip addr) to show a phone link.",
            "hint_ar": "افتح أحد هذه الروابط على هاتف متصل بالشبكة نفسها. رفع الملفات يعمل عبر http، أما الميكروفون "
                       "فيحتاج https على الهاتف." if urls else
                       "اضبط QIRAATI_LAN_HOST على عنوان هذا الحاسوب في الشبكة المحلية لإظهار رابط الهاتف."}


# ---------------------------------------------------------------- frontend

@lru_cache(maxsize=4)
def _index_html(stamp: tuple) -> str:
    """index.html with ?v=<content hash> on the app's own assets: a browser never runs a stale app.js after an update."""
    import hashlib
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    for name in ("app.css", "app.js"):
        v = hashlib.sha1((STATIC / name).read_bytes()).hexdigest()[:10]
        html = html.replace(f"/static/{name}\"", f"/static/{name}?v={v}\"")
    return html


@app.get("/", include_in_schema=False)
def index():
    stamp = tuple((STATIC / n).stat().st_mtime_ns for n in ("index.html", "app.css", "app.js"))
    return HTMLResponse(_index_html(stamp), headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=STATIC), name="static")


def main() -> None:
    import uvicorn
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    host, port = os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", "8000"))
    https_port = os.environ.get("QIRAATI_HTTPS_PORT", "").strip()
    level = os.environ.get("LOG_LEVEL", "info").lower()
    if not https_port:
        uvicorn.run(app, host=host, port=port, log_level=level)
        return
    # http and https side by side (phones need https for the microphone): one process, one model, two listeners
    from .tls import ensure_cert
    cert, key = ensure_cert(Path(os.environ.get("QIRAATI_TLS_DIR", Path(os.environ.get("QIRAATI_CACHE", "qiraati_cache"))
                                                  / "tls")), _lan_ips())

    async def serve():
        servers = [uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level=level)),
                   # the app's lifespan (model load) runs once, on the http listener
                   uvicorn.Server(uvicorn.Config(app, host=host, port=int(https_port), log_level=level,
                                                 ssl_certfile=str(cert), ssl_keyfile=str(key), lifespan="off"))]
        await asyncio.gather(*(s.serve() for s in servers))
    asyncio.run(serve())


if __name__ == "__main__":
    main()
