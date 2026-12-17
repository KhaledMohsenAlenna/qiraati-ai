"""service/: pre-flight gate, Arabic feedback, Service core (framework-free) and a FastAPI wrapper (app.py)."""
from .core import SCHEMA_VERSION, Service
from .preflight import preflight

__all__ = ["SCHEMA_VERSION", "Service", "preflight"]
