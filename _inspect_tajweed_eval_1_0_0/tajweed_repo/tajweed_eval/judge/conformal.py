"""Three-way conformal thresholds per stratum, a shift-robust version for children, and adaptive updates.

Scores: higher = more likely an error. For a stratum with n correct-reading scores and m error scores:
  reject  when s > t_reject,  t_reject = the ceil((1-alpha)(n+1))-th smallest correct score  -> P(reject | correct) <= alpha
  accept  when s < t_accept,  t_accept = the floor(beta(m+1))-th smallest error score         -> P(accept | error) <= beta
  (accept also needs s <= t_reject), uncertain otherwise.
A stratum (rule x tempo tier) that is too small for a side borrows that side from the next level up
(rule -> family; never across families, whose scorers differ). That side then reports the level it used; a
family with no calibration data gets no thresholds (uncertain, 'not calibrated').

Children: split-conformal guarantees assume the test reader looks like the calibration readers. With 9 children
there is no child calibration set, so child thresholds come from the adult pools at a robust level (Cauchois, Gupta &
Duchi, "Robust validation: confident predictions even when distributions shift", JASA 2024). Over an f-divergence
ball of radius rho the level 1-alpha becomes g^{-1}_{f,rho}(1-alpha). rho is the divergence of the children's
conformal p-values (against the adult pools) from uniform, taken at an upper bootstrap quantile over child speakers.
If the robust level reaches 1, the side has no threshold: children get uncertain instead of a guessed verdict.

Adaptive conformal inference (Gibbs & Candes, NeurIPS 2021): after launch each reviewed verdict moves that
stratum's alpha_t (or beta_t) by gamma * (target - miss), so the realised error rates track the targets under drift."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

LEVELS = (("rule", "tier"), ("rule",))                     # graded only against the rule's own calibration data
FAMILY_LEVELS = (("rule", "tier"), ("rule",), ("family",))  # opt-in: borrow the family pool (same scorer, other rules)


@dataclass(frozen=True)
class Thresholds:
    t_reject: float
    t_accept: float
    level_reject: str
    level_accept: str
    n_ok: int
    n_err: int
    q_reject: float          # the level actually used (1-alpha, or its robust version)
    q_accept: float
    alpha_eff: float = float("nan")   # the FR bound this reject threshold actually gives: 1 - k/(n+1)


def _key(d: dict, level: tuple) -> tuple:
    return tuple(d.get(k) for k in level)


def upper_quantile(ok: np.ndarray, tau: float) -> float:
    """t with P(s_new > t) <= 1 - tau for exchangeable scores; inf if n is too small."""
    n = len(ok)
    k = math.ceil(tau * (n + 1) - 1e-9)
    return float(ok[k - 1]) if 1 <= k <= n else math.inf


def lower_quantile(err: np.ndarray, tau: float) -> float:
    """t with P(s_new < t) <= tau; -inf if m is too small."""
    m = len(err)
    k = math.floor(tau * (m + 1) + 1e-9)
    return float(err[k - 1]) if 1 <= k <= m else -math.inf


# ---------------------------------------------------------------- f-divergence robust levels (Cauchois et al.)

def _f(name: str):
    if name == "chi2":
        return lambda t: (t - 1.0) ** 2
    if name == "kl":
        return lambda t: t * math.log(t) if t > 0 else 0.0
    raise ValueError(name)


def g_fn(beta: float, rho: float, div: str = "chi2") -> float:
    """g_{f,rho}(beta) = inf{z in [0, beta]: beta f(z/beta) + (1-beta) f((1-z)/(1-beta)) <= rho}."""
    if rho <= 0 or beta <= 0:
        return beta
    if beta >= 1:
        return 1.0
    f = _f(div)
    h = lambda z: beta * f(z / beta) + (1 - beta) * f((1 - z) / (1 - beta))
    if h(0.0) <= rho:
        return 0.0
    lo, hi = 0.0, beta                                  # h decreases on [0, beta] to h(beta) = 0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if h(mid) <= rho else (mid, hi)
    return hi


def g_inv(tau: float, rho: float, div: str = "chi2") -> float:
    """sup{beta in [tau, 1]: g(beta) <= tau}: the calibration level that keeps coverage tau under a rho-shift."""
    if rho <= 0:
        return tau
    if g_fn(1 - 1e-12, rho, div) <= tau:
        return 1.0
    lo, hi = tau, 1 - 1e-12
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if g_fn(mid, rho, div) <= tau else (lo, mid)
    return lo


TAIL_BINS = (0.0, 0.5, 0.75, 0.9, 0.95, 1.0)      # finer where the reject threshold lives


def divergence_from_uniform(u: np.ndarray, div: str = "chi2", edges=TAIL_BINS) -> float:
    q = np.diff(edges); c = np.histogram(np.clip(u, 0, 1), bins=edges)[0].astype(float)
    p = (c + 0.5) / (c.sum() + 0.5 * len(c))       # Jeffreys smoothing: never exactly 0
    if div == "chi2":
        return float(((p - q) ** 2 / q).sum())
    return float((p * np.log(p / q)).sum())


@dataclass(frozen=True)
class ShiftRadius:
    rho: float               # the radius used: upper bootstrap quantile over speakers
    rho_point: float
    n_scores: int
    n_speakers: int
    div: str
    note: str = ""


def estimate_radius(u: np.ndarray, speakers: np.ndarray, div: str = "chi2", q: float = 0.9, B: int = 400,
                    seed: int = 0, fallback: float = 0.5) -> ShiftRadius:
    """u: conformal p-values of child correct-reading scores against the adult pools. Uniform u = no shift."""
    u = np.asarray(u, float); speakers = np.asarray(speakers)
    spk = np.unique(speakers)
    if len(u) < 5 or len(spk) < 2:
        return ShiftRadius(fallback, float("nan"), len(u), len(spk), div, "too few child speakers: fallback radius")
    point = divergence_from_uniform(u, div)
    rng = np.random.default_rng(seed); by = {s: u[speakers == s] for s in spk}
    boots = [divergence_from_uniform(np.concatenate([by[s] for s in rng.choice(spk, len(spk))]), div) for _ in range(B)]
    return ShiftRadius(float(np.quantile(boots, q)), point, len(u), len(spk), div)


# ---------------------------------------------------------------- Mondrian calibrator with ACI state

@dataclass
class MondrianConformal:
    alpha: float = 0.01
    beta: float = 0.10
    levels: tuple = LEVELS
    alpha_cap: float = 0.02         # a pool too small for alpha may use its max score if 1/(n+1) <= alpha_cap
    pools: dict = field(default_factory=dict)          # (level index, key) -> (sorted ok, sorted err)
    alpha_t: dict = field(default_factory=dict)        # ACI state per (rule, tier)
    beta_t: dict = field(default_factory=dict)
    alpha_cap_rules: dict = field(default_factory=dict)  # rule -> its own alpha_cap
    accept_family: bool = False     # M4: a rule with too few errors for beta takes its ACCEPT side from the family
    family_err: dict = field(default_factory=dict)       # family -> sorted error scores (accept side only)

    def fit(self, scores: np.ndarray, is_error: np.ndarray, keys: list[dict]) -> "MondrianConformal":
        self.pools = {}
        buckets: dict = {}
        fam: dict = {}
        for s, e, d in zip(np.asarray(scores, float), np.asarray(is_error, bool), keys):
            if not np.isfinite(s):
                continue
            for li, lev in enumerate(self.levels):
                b = buckets.setdefault((li, _key(d, lev)), ([], []))
                b[int(e)].append(float(s))
            if e:
                fam.setdefault(d.get("family"), []).append(float(s))
        self.pools = {k: (np.sort(ok), np.sort(err)) for k, (ok, err) in buckets.items()}
        self.family_err = {k: np.sort(v) for k, v in fam.items()}
        return self

    def _first(self, key: dict, side: int, ok_fn) -> tuple[np.ndarray, str]:
        for li, lev in enumerate(self.levels):
            pool = self.pools.get((li, _key(key, lev)))
            if pool is not None and ok_fn(pool[side]):
                return pool[side], "/".join(lev) or "all"
        for li in range(len(self.levels) - 1, -1, -1):          # too small everywhere: largest pool, no threshold
            pool = self.pools.get((li, _key(key, self.levels[li])))
            if pool is not None:
                return pool[side], "/".join(self.levels[li]) + " (too small)"
        return np.zeros(0), "none"

    def _reject_side(self, key: dict, tau_r: float, robust: bool) -> tuple[float, str, int, float]:
        """(t_reject, level, n, alpha_eff). Order: rule x tier, rule, then the rule's own pool at its maximum
        (FR <= 1/(n+1) <= alpha_cap) before borrowing the family pool; family exact, family at its maximum.
        The maximum is never used for children: the robust level is the point there."""
        tried = []
        for li, lev in enumerate(self.levels):
            pool = self.pools.get((li, _key(key, lev)))
            if pool is None or not len(pool[0]):
                continue
            ok = pool[0]; name = "/".join(lev); tried.append((ok, name))
            t = upper_quantile(ok, tau_r) if tau_r < 1 else math.inf
            if math.isfinite(t):
                k = math.ceil(tau_r * (len(ok) + 1) - 1e-9)
                return t, name, len(ok), 1 - k / (len(ok) + 1)
            cap = self.alpha_cap_rules.get(key.get("rule"), self.alpha_cap)
            if li >= 1 and not robust and 1 / (len(ok) + 1) <= cap:
                return float(ok[-1]), name + " (max)", len(ok), 1 / (len(ok) + 1)
        if tried:
            return math.inf, tried[-1][1] + " (too small)", len(tried[-1][0]), float("nan")
        return math.inf, "none", 0, float("nan")

    def thresholds(self, key: dict, radius: ShiftRadius | None = None, beta: float | None = None) -> Thresholds:
        """beta overrides the accept-side target for this call (product modes); the reject side never changes."""
        k = (key.get("rule"), key.get("tier"))
        a = self.alpha_t.get(k, self.alpha)
        b = beta if beta is not None else self.beta_t.get(k, self.beta)
        tau_r, tau_a = 1 - a, b
        robust = radius is not None and radius.rho > 0
        if robust:
            tau_r = g_inv(tau_r, radius.rho, radius.div)
            tau_a = 1 - g_inv(1 - tau_a, radius.rho, radius.div)
        t_r, lev_r, n_ok, a_eff = self._reject_side(key, tau_r, robust)
        err, lev_a = self._first(key, 1, lambda x: math.isfinite(lower_quantile(x, tau_a)))
        if (self.accept_family and tau_a > 0 and not math.isfinite(lower_quantile(err, tau_a))
                and lev_r != "none"):
            fe = self.family_err.get(key.get("family"), np.zeros(0))
            if math.isfinite(lower_quantile(fe, tau_a)):
                err, lev_a = fe, "family (accept only)"
        return Thresholds(t_r, lower_quantile(err, tau_a) if tau_a > 0 else -math.inf,
                          lev_r, lev_a, n_ok, len(err), tau_r, tau_a, a_eff)

    def p_value(self, key: dict, s: float) -> float:
        """Where s falls among the correct-reading scores of the pool used for rejects (for the shift estimate)."""
        ok, _ = self._first(key, 0, lambda x: math.isfinite(upper_quantile(x, 1 - self.alpha)))
        return (np.searchsorted(ok, s, side="right") + 0.5) / (len(ok) + 1) if len(ok) else 0.5

    def error_rank(self, key: dict, s: float) -> float:
        """How error-like s is against the adult wrong readings of this rule: (#errors <= s + 1) / (m + 1). Small means
        below almost every adult error. A rule-free scale, so child slots of different rules can be pooled."""
        err, _ = self._first(key, 1, lambda x: len(x) > 0)
        return (np.searchsorted(err, s, side="right") + 1) / (len(err) + 1) if len(err) else 1.0

    def update(self, key: dict, verdict: str, reviewer_label: str, gamma: float = 0.005) -> tuple[float, float]:
        """ACI step for one reviewed verdict. reviewer_label: 'correct' or 'error'."""
        k = (key.get("rule"), key.get("tier"))
        if reviewer_label == "correct":
            miss = float(verdict == "reject")
            self.alpha_t[k] = float(np.clip(self.alpha_t.get(k, self.alpha) + gamma * (self.alpha - miss), 0.0, 0.5))
        elif reviewer_label == "error":
            miss = float(verdict == "accept")
            self.beta_t[k] = float(np.clip(self.beta_t.get(k, self.beta) + gamma * (self.beta - miss), 0.0, 0.5))
        else:
            raise ValueError("reviewer_label must be 'correct' or 'error'")
        return self.alpha_t.get(k, self.alpha), self.beta_t.get(k, self.beta)

    def to_dict(self) -> dict:
        return {"alpha": self.alpha, "beta": self.beta, "alpha_cap": self.alpha_cap,
                "alpha_cap_rules": dict(self.alpha_cap_rules), "accept_family": self.accept_family,
                "family_err": {str(k): v.tolist() for k, v in self.family_err.items()},
                "levels": [list(l) for l in self.levels],
                "pools": [[li, list(key), ok.tolist(), err.tolist()] for (li, key), (ok, err) in self.pools.items()],
                "alpha_t": [[list(k), v] for k, v in self.alpha_t.items()],
                "beta_t": [[list(k), v] for k, v in self.beta_t.items()]}

    @classmethod
    def from_dict(cls, d: dict) -> "MondrianConformal":
        c = cls(d["alpha"], d["beta"], tuple(tuple(l) for l in d["levels"]), d.get("alpha_cap", d["alpha"]))
        c.pools = {(li, tuple(k)): (np.asarray(ok, float), np.asarray(err, float)) for li, k, ok, err in d["pools"]}
        c.alpha_t = {tuple(k): v for k, v in d["alpha_t"]}; c.beta_t = {tuple(k): v for k, v in d["beta_t"]}
        c.alpha_cap_rules = dict(d.get("alpha_cap_rules") or {})
        c.accept_family = bool(d.get("accept_family", False))
        c.family_err = {k: np.asarray(v, float) for k, v in (d.get("family_err") or {}).items()}
        return c
