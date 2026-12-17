"""Framework-free service core: pre-flight gate -> assess() (Stages 1-3) -> structured response with Mushaf colours
and Arabic tips. A judge.json on disk is reloaded when it changes (thresholds and pools hot-swap without a restart).
The FastAPI app (service/app.py) is a thin wrapper around Service.handle()."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from ..judge import MODES, Judge
from .preflight import preflight

COLOR = {"correct": "green", "needs_correction": "red"}         # everything else stays uncoloured (no '?' badges)
SCHEMA_VERSION = "1.0"                                          # frozen API schema v1 (api_schema.py)


class Service:
    def __init__(self, judge_path: str | Path | None = None, cache_dir: str | Path | None = None, runner=None,
                 default_mode: str = "standard"):
        self.judge_path = Path(judge_path) if judge_path else None
        self.cache_dir, self.runner, self.default_mode = cache_dir, runner, default_mode
        self._judge, self._mtime, self._lock = None, None, threading.Lock()

    def judge(self) -> Judge | None:
        """Current judge; reloads judge.json when its modification time changes (hot reload)."""
        if self.judge_path is None or not self.judge_path.exists():
            return self._judge
        m = self.judge_path.stat().st_mtime_ns
        if m != self._mtime:
            with self._lock:
                if m != self._mtime:
                    self._judge, self._mtime = Judge.load(self.judge_path), m
        return self._judge

    def set_judge(self, judge: Judge) -> None:
        self._judge, self._mtime = judge, None

    def handle(self, wave: np.ndarray, passage, age: float | None = None, mode: str | None = None,
               posteriors=None, clip_id: str = "clip", gender: str = "m", validate: bool = True) -> dict:
        """-> a schema v1 response (api_v1.py): items with decision, colour, guarantee tier, measurement and Arabic
        feedback; word-level integrity (lahn jali), waqf decisions and madd consistency hints."""
        from ..assessment import assess
        t0 = time.perf_counter()
        mode = mode or self.default_mode
        if mode not in MODES:
            raise ValueError(f"mode must be one of {sorted(MODES)}")
        pf = preflight(wave)
        base = {"schema_version": SCHEMA_VERSION, "mode": mode,
                "preflight": {"ok": pf.ok, "problems": pf.problems, "warnings": pf.warnings, "metrics": pf.metrics,
                              "messages_ar": pf.messages("ar"), "messages_en": pf.messages("en")}}
        if not pf.ok:                                   # never spend GPU on audio we would not judge
            return {**base, "status": "rerecord", "items": [], "timings_ms": {"total_ms": _ms(t0)}}
        judge = self.judge()
        a = assess(wave, passage, judge=judge, age=age, runner=self.runner, posteriors=posteriors,
                   cache_dir=self.cache_dir, clip_id=clip_id, mode=mode)
        from ..api_v1 import to_api_v1
        dt = judge.config.duration_target if judge is not None else None
        child = (judge.info.get("child_green_empirical") if judge is not None else None) or None
        api = to_api_v1(a, MODES[mode], gender, dt, child)
        api["timings_ms"] = {**api.get("timings_ms", {}), "total_ms": _ms(t0)}
        out = {**base, "status": "rerecord" if api["rerecord_recommended"] else "ok", **api}
        if validate:
            from ..api_schema import validate as _validate
            _validate(out)
        return out


def _ms(t0: float) -> float:
    return round(1000 * (time.perf_counter() - t0), 1)
