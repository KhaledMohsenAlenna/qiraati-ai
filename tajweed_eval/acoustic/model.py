"""Model runner: padded audio -> per-frame log-probabilities of every head, cached by audio + model + rules version."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..cache import audio_hash, cache_key
from .padding import SR, pad_clip
from .vocab import Vocab

HEADS = ("phonemes", "ghonna", "qalqla", "tafkheem_or_taqeeq", "hams_or_jahr", "shidda_or_rakhawa", "itbaq",
         "safeer", "tikraar", "tafashie", "istitala")


@dataclass
class Posteriors:
    heads: dict                 # head name -> (T, V) float32 log-probabilities
    vocab: Vocab
    fps: float
    offset_s: float             # where the original audio starts inside the padded audio
    orig_dur_s: float
    wave: np.ndarray            # the padded audio the model heard (16 kHz)

    @property
    def phonemes(self) -> np.ndarray: return self.heads["phonemes"]
    @property
    def n_frames(self) -> int: return self.phonemes.shape[0]
    def t(self, frame: float) -> float: return frame / self.fps

    @property
    def orig_end_s(self) -> float: return self.offset_s + self.orig_dur_s


def _vocab_from_tokenizer(tk) -> Vocab:
    def table(level):
        v = tk.level_to_id_vocab[level]; k0 = next(iter(v))
        return ({int(k): str(t) for k, t in v.items()} if isinstance(k0, (int, np.integer))
                else {int(i): str(t) for t, i in v.items()})
    id2tok = table("phonemes"); tok2id = {t: i for i, t in id2tok.items()}
    en = getattr(tk, "sifat_level_to_id_to_en_vocab", {}) or {}
    sifa = {}
    for level, pos_name in (("ghonna", "maghnoon"), ("qalqla", "moqalqal")):
        names = {int(i): str(t) for i, t in en.get(level, {}).items()} or table(level)
        pos = [i for i, t in names.items() if t.strip("[]") == pos_name] or \
              [i for i, t in names.items() if "PAD" not in t and not any(x in t for x in ("لا", "غير", "not"))]
        neg = [i for i, t in names.items() if "PAD" not in t and i not in pos]
        if len(pos) == 1 and len(neg) == 1:
            sifa[level] = (pos[0], neg[0])
    tn = {int(i): str(t) for i, t in en.get("tafkheem_or_taqeeq", {}).items()} or \
        (table("tafkheem_or_taqeeq") if "tafkheem_or_taqeeq" in getattr(tk, "level_to_id_vocab", {}) else {})
    pos = [i for i, t in tn.items() if t.strip("[]") == "mofakham"]
    neg = [i for i, t in tn.items() if t.strip("[]") == "moraqaq"]
    if len(pos) == 1 and len(neg) == 1:                  # M3: heavy vs light (low_mofakham counts as neither)
        sifa["tafkheem_or_taqeeq"] = (pos[0], neg[0])
    # the head's third class: the lowest degree of heaviness (an isti'la letter with kasra, e.g. خِ قِ). A correct
    # خِ is mostly this class, so heavy-vs-light without it reads a well-pronounced isti'la letter as "light".
    low = [i for i, t in tn.items() if t.strip("[]") in ("low_mofakham", "أدنى المفخم")]
    if "tafkheem_or_taqeeq" in sifa and len(low) == 1:
        sifa["tafkheem_low"] = (low[0], low[0])
    return Vocab(tok2id, tok2id["[PAD]"], sifa)


class ModelRunner:
    """Wraps quran_muaalem.Muaalem. `run(wave, ref_output)` pads, runs once, and caches every head to disk."""
    model_version = "quran-muaalem/muaalem-model-v3_2"

    def __init__(self, cache_dir: str | Path = "stage2_cache", device: str | None = None):
        import torch  # noqa: F401
        try:   # transformers 5.x lacks this private constant, which quran_muaalem 0.3.0 imports
            import transformers.models.wav2vec2_bert.modeling_wav2vec2_bert as _w
            if not hasattr(_w, "_HIDDEN_STATES_START_POSITION"):
                _w._HIDDEN_STATES_START_POSITION = 2
        except ImportError:
            pass
        from quran_muaalem import Muaalem
        import torch
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.muaalem = Muaalem(device=self.device, dtype=torch.float16 if self.device == "cuda" else torch.float32)
        self.muaalem.model.eval()
        self.vocab = _vocab_from_tokenizer(self.muaalem.multi_level_tokenizer)
        self.cache_dir = Path(cache_dir); self.cache_dir.mkdir(parents=True, exist_ok=True)
        # One forward at a time: the outputs are captured with a forward hook on the shared model, so two concurrent
        # calls (a web server with several worker threads) would each see the other's hook fire and could read the
        # other request's posteriors.
        self._lock = threading.Lock()

    def _forward(self, w: np.ndarray, ref_output):
        cap = {}
        with self._lock, self.torch.inference_mode():
            hk = self.muaalem.model.register_forward_hook(lambda m, i, o: cap.__setitem__("o", o))
            try:
                self.muaalem([w], [ref_output], sampling_rate=SR)
            finally:
                hk.remove()
            d = cap["o"][0]
            return {k: d[k][0].float().log_softmax(-1).cpu().numpy().astype(np.float32) for k in HEADS if k in d}

    def run(self, wave: np.ndarray, ref_output, seed: int = 0, namespace: str | None = None) -> Posteriors:
        """namespace: extra cache-key part for callers whose `ref_output` varies for the same audio (the sifa heads
        depend on it; the default Hafs key is unchanged when it is None)."""
        padded, off = pad_clip(wave, seed)
        key = cache_key(audio_hash(np.asarray(wave, np.float32).tobytes()), self.model_version)
        if namespace:
            key += f":{namespace}"
        f = self.cache_dir / (hashlib.sha1(key.encode()).hexdigest()[:20] + ".npz")
        heads = meta = None
        if f.exists():
            try:                                          # close the archive (a bare np.load leaks the file handle)
                with np.load(f) as z:
                    heads = {k: z[k] for k in z.files if k != "_meta"}
                    meta = json.loads(str(z["_meta"]))
            except Exception:                             # a truncated / corrupt cache file is a miss, not an error
                heads = meta = None
        if heads is None:
            heads = self._forward(padded, ref_output)
            meta = {"key": key, "fps": heads["phonemes"].shape[0] / (len(padded) / SR)}
            # write atomically: a crash or a concurrent writer must never leave a half-written .npz behind
            fd, tmp = tempfile.mkstemp(dir=self.cache_dir, suffix=".npz.tmp")
            try:
                with os.fdopen(fd, "wb") as fh:
                    np.savez_compressed(fh, _meta=json.dumps(meta), **heads)
                os.replace(tmp, f)
            except OSError:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        return Posteriors(heads, self.vocab, float(meta["fps"]), off, len(wave) / SR, padded)
