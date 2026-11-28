"""Statistics: prompt-clustered bootstrap, paired comparison, Holm, Cohen's kappa."""
from __future__ import annotations

import numpy as np

N_BOOT = 10_000


def cluster_bootstrap_mean(per_prompt: np.ndarray, n_boot: int = N_BOOT, seed: int = 0,
                           alpha: float = 0.05) -> tuple[float, float, float, np.ndarray]:
    """per_prompt: per-prompt pass rate r_p (prompt = unit of resampling).
    -> (mean, lo, hi, bootstrap distribution)."""
    x = np.asarray(per_prompt, float)
    if x.size == 0:
        return float("nan"), float("nan"), float("nan"), np.array([])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    dist = x[idx].mean(1)
    lo, hi = np.quantile(dist, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi), dist


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOT, seed: int = 1, alpha: float = 0.05):
    """Delta = mean(a - b), resampling prompts jointly. -> (delta, lo, hi, dist)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return cluster_bootstrap_mean(d, n_boot, seed, alpha)


def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import wilcoxon
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def cohen_kappa(y1, y2, labels=None) -> float:
    y1, y2 = list(y1), list(y2)
    if not y1:
        return float("nan")
    labels = labels or sorted(set(y1) | set(y2))
    n = len(y1)
    po = sum(a == b for a, b in zip(y1, y2)) / n
    pe = sum((y1.count(c) / n) * (y2.count(c) / n) for c in labels)
    if pe >= 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


def kappa_with_ci(y1, y2, labels=None, n_boot: int = 2000, seed: int = 0) -> dict:
    y1, y2 = np.asarray(y1, object), np.asarray(y2, object)
    n = len(y1)
    k = cohen_kappa(y1, y2, labels)
    po = float(np.mean(y1 == y2)) if n else float("nan")
    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(n_boot if n > 1 else 0):
        i = rng.integers(0, n, n)
        ks.append(cohen_kappa(y1[i], y2[i], labels))
    ks = np.array([v for v in ks if not np.isnan(v)])
    lo, hi = (np.quantile(ks, [0.025, 0.975]) if ks.size else (np.nan, np.nan))
    return {"n": n, "po": po, "kappa": k, "kappa_lo": float(lo), "kappa_hi": float(hi)}


def confusion(y_true, y_pred, labels) -> np.ndarray:
    m = np.zeros((len(labels), len(labels)), int)
    pos = {l: i for i, l in enumerate(labels)}
    for t, p in zip(y_true, y_pred):
        if t in pos and p in pos:
            m[pos[t], pos[p]] += 1
    return m


def prf(y_true, y_pred, positive="pass") -> dict:
    tp = sum(t == positive and p == positive for t, p in zip(y_true, y_pred))
    fp = sum(t != positive and p == positive for t, p in zip(y_true, y_pred))
    fn = sum(t == positive and p != positive for t, p in zip(y_true, y_pred))
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (tp and prec + rec) else float("nan")
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def verdict_interval(lo: float, hi: float) -> str:
    """CI-based call for a directional hypothesis 'effect > 0'."""
    if lo > 0:
        return "supported"
    if hi < 0:
        return "not supported"
    return "inconclusive"
