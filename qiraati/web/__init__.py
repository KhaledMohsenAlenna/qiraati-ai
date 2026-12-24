"""Qiraati web app: a FastAPI service and a bilingual (Arabic RTL / English LTR) single-page frontend.

    qiraati-web                     # or: python -m qiraati.web  /  uvicorn qiraati.web.app:app

Environment: QIRAATI_BACKEND (muaalem | synthetic), QIRAATI_DEVICE, QIRAATI_CACHE, QIRAATI_HAFS_JUDGE,
QIRAATI_PRELOAD (1: load the model at startup), QIRAATI_MAX_UPLOAD_MB, QIRAATI_MAX_SECONDS, QIRAATI_WORKERS,
HOST / PORT."""
