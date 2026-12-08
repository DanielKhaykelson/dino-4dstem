"""flyback.py -- find the scan raster (and the flyback frames) in a stream.

Vendored from the cellulose low-dose 4D-STEM work
(``celldenoise/preprocess.py::find_raster``), which is the reference
implementation; the comments below keep the reasons its earlier versions were
wrong, because each one is a trap worth not re-entering.

Why this is needed
------------------
A continuously-streamed scan keeps recording while the beam flies back to the
start of the next row.  Those frames are not probe positions.  Counted as if
they were, the map shears and -- worse -- the descanned beam lays a bright
streak across the detector that reads as a spurious reflection, which in that
study was the strongest apparent reflection in the dataset.

How it is found
---------------
The descan makes this unambiguous and specimen-independent: within a row the
pattern centre ramps steadily along the fast axis, and the flyback returns it
in one or two frames with a large step of the opposite sign.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np


def find_raster(centre_x, period: Optional[int] = None,
                n_flyback: Optional[int] = None,
                jump_px: float = 10.0) -> dict:
    """Locate the row period and the flyback block from the descan.

    Returns ``period``, ``n_scan``, ``n_flyback``, ``fly_phase``,
    ``f0_phase``, ``keep`` and ``confidence`` (the share of detected jumps
    falling inside the flyback block -- below ~0.5 the raster was not found
    cleanly and the answer should not be trusted).
    """
    x = np.asarray(centre_x, dtype=np.float64)
    n = int(np.sum(np.isfinite(x)))
    if n < 50:
        raise ValueError("too few usable frame centres to find a raster")
    x = x[:n]
    x = np.where(np.isfinite(x), x, np.nanmedian(x))

    d = np.diff(x, prepend=x[0])
    ramp = float(np.median(d))
    jumps = np.flatnonzero(d * np.sign(ramp) < -abs(jump_px))
    if len(jumps) < 4:
        raise ValueError(
            f"only {len(jumps)} flyback jumps found; the raster could not be "
            "located from the descan. If the descan is compensated the beam "
            "centre does not ramp, and this method cannot work -- enter the "
            "grid by hand.")

    if period is None:
        # Autocorrelation alone picks harmonics (it chose 20 instead of 57 on
        # scan_01), so score each candidate by how tightly the jumps cluster
        # in phase -- only the true period can make them line up.
        best_p, best_s = None, -1.0
        for pp in range(25, min(160, max(26, len(x) // 8))):
            c = np.bincount(jumps % pp, minlength=pp)
            w = max(sum(c[(k + j) % pp] for j in range(3)) for k in range(pp))
            sc = (w / len(jumps)) - 3.0 / pp        # penalise short periods
            if sc > best_s:
                best_p, best_s = pp, sc
        period = int(best_p)
        # The jump score cannot tell a period from its half when something
        # jumps mid-row too (one dataset: a 104-frame row with a small kink and
        # sample-induced jumps at ~52 picked 52).  The descan itself can:
        # folded at the true period every row repeats the same sawtooth,
        # folded at half of it the two halves sit at different levels.
        # Take a multiple only when it fits clearly better (< half the
        # misfit); at a correct period the multiples fit the same.
        r1 = _fold_misfit(x, period)
        for m in (2, 3):
            if _fold_misfit(x, m * period) < 0.5 * r1:
                period *= m
                break

    cnt = np.bincount(jumps % period, minlength=period)

    if n_flyback is None:
        # The jump-phase cluster.  "smallest window holding 90% of jumps" is
        # too greedy -- stray jumps at random phases drag the width from a
        # true 7 up to 19.  Require each phase to carry a real share of the
        # peak instead.  (A fold-the-ramp estimator was tried here and is
        # worse on real data: it reported 52+5 on all six beamDamage scans
        # against a recorded 48+9 / 49+8, because real settling frames do
        # carry jumps and this cluster is what captures them.)
        peak = int(cnt.max())
        hot = cnt >= max(0.25 * peak, 2)
        k0 = int(np.argmax(cnt))
        lo = hi = k0
        while hot[(lo - 1) % period] and (k0 - lo) < period // 2:
            lo -= 1
        while hot[(hi + 1) % period] and (hi - k0) < period // 2:
            hi += 1
        n_flyback = (hi - lo + 1) + 2            # the descan needs to settle
    n_flyback = int(min(max(int(n_flyback), 1), period - 1))

    start, best = 0, -1
    for k in range(period):
        w = sum(cnt[(k + j) % period] for j in range(n_flyback))
        if w > best:
            best, start = w, k
    # Report the ABSOLUTE phase. Returning only an f0 and assuming "flyback is
    # the last n_flyback phases" silently breaks whenever something else picks
    # a different f0 -- that mistake marked phases 48-56 as flyback when the
    # jumps were at 39-46, keeping the real flyback and discarding good frames.
    fly_phase = int(start % period)
    f0_phase = int((start + n_flyback) % period)
    idx = np.arange(n)
    keep = ((idx - f0_phase) % period) < (period - n_flyback)
    return dict(period=int(period), n_scan=int(period - n_flyback),
                n_flyback=int(n_flyback), fly_phase=fly_phase,
                f0_phase=f0_phase, keep=keep,
                confidence=float(best / len(jumps)), ramp_px=ramp,
                n_jumps=int(len(jumps)), jumps=jumps)


def _fold_misfit(x: np.ndarray, P: int) -> float:
    """Median |beam x - its per-phase median| with the descan folded into
    rows of P frames, over the part of the series where the beam moves
    (lead-in / tail parked frames excluded).  inf if < 4 rows fit."""
    from scipy.ndimage import median_filter
    xm = median_filter(np.asarray(x, dtype=np.float64), 5, mode="nearest")
    act = np.flatnonzero(np.abs(np.diff(xm)) > 0.02)
    if len(act) < 2:
        return np.inf
    a, b = int(act[0]), int(act[-1])
    n = (b - a) // P
    if n < 4:
        return np.inf
    g = xm[a:a + n * P].reshape(n, P)
    return float(np.median(np.abs(g - np.median(g, axis=0))))


def _bin2(a: np.ndarray, b: int) -> np.ndarray:
    if b <= 1:
        return a
    H, W = (a.shape[0] // b) * b, (a.shape[1] // b) * b
    return a[:H, :W].reshape(H // b, b, W // b, b).sum(axis=(1, 3))


def _disc_centre(p: np.ndarray, r: float) -> tuple:
    """py4DSTEM-style origin: smooth by the probe radius, take the argmax,
    then the centre of mass inside 1.2 r of it.  A plain argmax lands on a
    hot pixel or a reflection; a whole-pattern CoM is dragged by diffuse
    scattering (cellulose find_centre)."""
    from scipy.ndimage import gaussian_filter
    a = np.asarray(p, dtype=np.float64)
    H, W = a.shape
    qy, qx = np.unravel_index(
        np.argmax(gaussian_filter(a, max(r, 1.0), mode="nearest")), (H, W))
    y0, y1 = max(0, int(qy - 1.2 * r) - 1), min(H, int(qy + 1.2 * r) + 2)
    x0, x1 = max(0, int(qx - 1.2 * r) - 1), min(W, int(qx + 1.2 * r) + 2)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    w = a[y0:y1, x0:x1] * (np.hypot(yy - qy, xx - qx) < 1.2 * r)
    w = np.maximum(w, 0)
    s = w.sum()
    if s <= 0:
        return float(qy), float(qx)
    return float((w * yy).sum() / s), float((w * xx).sum() / s)


def probe_radius(mean_pattern: np.ndarray, cy: float, cx: float) -> int:
    """Half-maximum radius of the direct beam from the radial profile of a
    large average (stable, unlike per-frame estimates)."""
    m = np.asarray(mean_pattern, dtype=np.float64)
    yy, xx = np.mgrid[0:m.shape[0], 0:m.shape[1]]
    rmax = int(np.hypot(*m.shape)) + 1
    ri = np.clip(np.hypot(yy - cy, xx - cx).astype(int), 0, rmax)
    prof = (np.bincount(ri.ravel(), m.ravel(), rmax + 1)
            / np.maximum(np.bincount(ri.ravel(), minlength=rmax + 1), 1))
    core = prof[:4].mean()
    return max(2, int(np.argmax(prof < core / 2)))


def frame_signals(get_frame: Callable[[int], np.ndarray], n: int,
                  binning: int = 2,
                  progress: Optional[Callable[[int, int], None]] = None,
                  cancel: Optional[Callable[[], bool]] = None) -> dict:
    """One pass over the series: per-frame disc centre (x, y) in FULL-
    resolution detector pixels, bright-field counts and total counts.

    Frames are binned for speed; centres are converted back so the 10-px
    flyback-jump threshold keeps its meaning.
    """
    n = int(n)
    b = max(1, int(binning))
    step = max(1, n // 200)
    acc = None
    for i in range(0, n, step):
        f = _bin2(np.asarray(get_frame(i), dtype=np.float64), b)
        acc = f if acc is None else acc + f
    mean = acc / len(range(0, n, step))
    cy0, cx0 = _disc_centre(mean, 20.0 / b)
    rb = probe_radius(mean, cy0, cx0)
    H, W = mean.shape
    yy, xx = np.mgrid[0:H, 0:W]
    bfmask = np.hypot(yy - cy0, xx - cx0) < (rb + 2.0 / b)
    cx = np.full(n, np.nan)
    cy = np.full(n, np.nan)
    bf = np.zeros(n)
    tot = np.zeros(n)
    every = max(1, n // 100)
    for i in range(n):
        if cancel is not None and cancel():
            raise RuntimeError("cancelled")
        f = _bin2(np.asarray(get_frame(i), dtype=np.float64), b)
        py, px = _disc_centre(f, rb)
        cy[i] = py * b + (b - 1) / 2.0
        cx[i] = px * b + (b - 1) / 2.0
        bf[i] = f[bfmask].sum()
        tot[i] = f.sum()
        if progress is not None and ((i + 1) % every == 0 or i + 1 == n):
            progress(i + 1, n)
    return dict(cx=cx, cy=cy, bf=bf, tot=tot, probe_r=rb * b)


def find_scan_start(signal, period: int, n_scan: int, n_rows: int,
                    phase: Optional[int] = None) -> dict:
    """First frame of the first row, by image coherence (cellulose
    find_scan_start).  The descan repeats every row and cannot tell a lead-in
    row from a real one; a correctly registered image has correlated
    neighbouring rows and a mis-registered one does not.  Only starts
    consistent with the raster phase are legal -- searching freely lets the
    best start land where flyback is inside the kept frames."""
    s = np.asarray(signal, dtype=np.float64)
    n = len(s)
    span = period * n_rows
    if span > n:
        raise ValueError(f"{n} frames cannot hold {n_rows} rows of "
                         f"{period} frames")
    hi = n - span + 1
    scores = np.full(hi, -np.inf)
    cands = (range(hi) if phase is None
             else range(int(phase) % period, hi, period))
    for f0 in cands:
        g = s[f0:f0 + span].reshape(n_rows, period)[:, :n_scan]
        if not np.all(np.isfinite(g)):
            continue
        c = [np.corrcoef(g[i], g[i + 1])[0, 1] for i in range(n_rows - 1)]
        c = [v for v in c if np.isfinite(v)]
        if c:
            scores[f0] = float(np.mean(c))
    f0 = int(np.argmax(scores))
    good = scores[np.isfinite(scores)]
    margin = float(scores[f0] - np.median(good)) if good.size else 0.0
    return dict(f0=f0, row_corr=float(scores[f0]), margin=margin)


def row_quality(centre_x, f0: int, period: int, n_scan: int,
                n_rows: int, rms_px: float = 2.0) -> np.ndarray:
    """Per-row slope check: fit a line to the descan over each row's scan
    frames; a row whose residual RMS exceeds rms_px does not ramp cleanly
    (typically the row straddling the lead-in) and is rejected."""
    x = np.asarray(centre_x, dtype=np.float64)
    t = np.arange(n_scan)
    ok = np.zeros(n_rows, dtype=bool)
    for r in range(n_rows):
        seg = x[f0 + r * period: f0 + r * period + n_scan]
        if len(seg) < n_scan or not np.all(np.isfinite(seg)):
            continue
        a = np.polyfit(t, seg, 1)
        ok[r] = float((seg - np.polyval(a, t)).std()) < rms_px
    return ok


# ---------------------------------------------------------------------------
# Robust raster (long rows, small descan, sample excursions)
# ---------------------------------------------------------------------------
# The jump recipe above assumes rows of <= 160 frames and a flyback step of
# more than 10 px.  One dataset broke both: rows of ~210-230 frames, a descan
# of only ~10 px per row (the step sat right at the threshold), and a sample
# feature that threw the fitted beam centre 50-80 px away for ~25 frames at
# the same place in many rows (each one a "jump" as large as a flyback).  The
# period is then taken from the descan SHAPE: folded at the true period every
# row repeats the same sawtooth; folded at any other length it does not.  It
# needs no threshold and is blind to excursions present in fewer than half the
# rows.  It replaces the jump recipe only when that one's period folds
# clearly worse (1.5x), so data the jump recipe already handles is unchanged.

def _jump_sign(d, jump_px, ramp) -> float:
    """Ramp direction (+1 / -1).  The flyback jumps go against the ramp, all
    in one direction (sample excursions jump both ways): on a slow descan
    (~0.06 px/frame) the median step of a median-filtered series is 0, so
    the jumps decide when they clearly do; else the median step's sign."""
    up = int((d > abs(jump_px)).sum()); dn = int((d < -abs(jump_px)).sum())
    if max(up, dn) >= 4 and max(up, dn) >= 2 * min(up, dn):
        return -1.0 if up > dn else 1.0
    return float(np.sign(ramp if ramp else 1.0))


def _clean(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    if ok.sum() < 50:
        raise ValueError("too few usable frame centres to find a raster")
    return np.where(ok, x, np.median(x[ok]))


def descan_axis(cx, cy, snap_deg: float = 10.0):
    """Direction of the flyback on the detector, from the jumps themselves.

    The scan rotation decides where the descan shows: along detector x
    (every dataset so far), along y, or on a diagonal - and the ramp may go
    either way.  The flyback is the one large step that repeats every row
    with the same vector (sample excursions throw the beam-centre fit out
    and back: varying, both ways), so the most repeated large step vector
    gives the direction.  Returns ("x" | "y" | "angle", unit vector) or
    None; within snap_deg of a detector axis that axis is used as it is
    (the validated recipes run on the raw cx / cy unchanged)."""
    from scipy.ndimage import median_filter
    try:
        x = _clean(cx)
        y = _clean(cy) if cy is not None else np.zeros_like(x)
    except ValueError:
        return None
    xm = median_filter(x, 5, mode="nearest")
    ym = median_filter(y, 5, mode="nearest")
    dx, dy = np.diff(xm), np.diff(ym)
    mad = lambda v: 1.4826 * float(np.median(np.abs(v - np.median(v))))
    noise = max(float(np.hypot(mad(dx), mad(dy))), 1e-3)
    m = np.hypot(dx, dy)
    J = np.flatnonzero(m > max(8.0 * noise, 1.0))
    if len(J) < 4:
        return None
    grp = np.split(J, np.flatnonzero(np.diff(J) > 3) + 1)
    V = np.array([(xm[min(len(xm) - 1, g[-1] + 2)] - xm[max(0, g[0] - 1)],
                   ym[min(len(ym) - 1, g[-1] + 2)] - ym[max(0, g[0] - 1)])
                  for g in grp])
    n = np.hypot(V[:, 0], V[:, 1])
    V, n = V[n > 0], n[n > 0]
    if len(V) < 4:
        return None
    ref = V if len(V) <= 3000 else V[np.linspace(0, len(V) - 1, 3000)
                                       .astype(int)]
    cnt = np.array([(np.hypot(*(V - v).T) < 0.35 * np.hypot(*v)).sum()
                    for v in ref])
    v0 = ref[int(np.argmax(cnt))]
    near = np.hypot(*(V - v0).T) < 0.35 * np.hypot(*v0)
    if near.sum() < 4:
        return None
    u = V[near].mean(axis=0)
    u = u / np.hypot(*u)
    c = np.cos(np.deg2rad(snap_deg))
    if abs(u[0]) >= c:
        return "x", np.array([1.0, 0.0])
    if abs(u[1]) >= c:
        return "y", np.array([0.0, 1.0])
    return "angle", u


def descan_signal(sig: dict):
    """The 1-D descan the raster recipes run on, and a label for it: raw cx
    (or cy) when the flyback is along a detector axis, else the beam
    position projected on the flyback direction."""
    ax = descan_axis(sig["cx"], sig.get("cy"))
    if ax is None or ax[0] == "x":
        return np.asarray(sig["cx"]), "x"
    if ax[0] == "y":
        return np.asarray(sig["cy"]), "y"
    u = ax[1]
    s = (np.asarray(sig["cx"], np.float64) * u[0]
         + np.asarray(sig["cy"], np.float64) * u[1])
    ang = float(np.degrees(np.arctan2(u[1], u[0])))
    return s, f"{ang:.0f} deg from x"


def _active(xm: np.ndarray) -> tuple:
    act = np.flatnonzero(np.abs(np.diff(xm)) > 0.02)
    if len(act) < 2:
        return 0, len(xm)
    return int(act[0]), int(act[-1]) + 1


def _fold(xm, a, b, P, demean=True):
    """Rows of floor(P) frames starting at round(a + r P); with demean each
    row's own median is removed (slow drift of the descan between rows)."""
    L = int(np.floor(P))
    n = int(np.floor((b - a - L) / P)) + 1 if b - a >= L else 0
    if n < 4 or L < 2:
        return None
    st = a + np.rint(np.arange(n) * P).astype(np.int64)
    g = xm[st[:, None] + np.arange(L)[None, :]]
    return g - np.median(g, axis=1, keepdims=True) if demean else g


def _misfit_adj(xm, a, b, P) -> float:
    """Median |row r+1 - row r| (rows NOT demeaned): unbiased by the number
    of rows, so long candidate periods get no free advantage, and a
    candidate much shorter than the row pays for the ramp height between
    its consecutive pieces."""
    g = _fold(xm, a, b, P, demean=False)
    if g is None:
        return np.inf
    return float(np.median(np.abs(np.diff(g, axis=0))))


def _misfit(xm, a, b, P) -> float:
    """Median |row - per-phase median| (rows demeaned): sharp in P because a
    wrong period drifts the phase by the error every row."""
    g = _fold(xm, a, b, P)
    if g is None:
        return np.inf
    return float(np.median(np.abs(g - np.median(g, axis=0))))


def _refine(xm, a, b, P, half=0.6, step=0.05):
    best = (np.inf, float(P))
    for q in np.arange(P - half, P + half + 1e-9, step):
        if q >= 2:
            best = min(best, (_misfit(xm, a, b, q), float(q)))
    return best


def robust_period(cx, pmin: int = 20) -> dict:
    """Row period (to 0.05 frame) from the folded descan: coarse from
    adjacent-row agreement (the shortest period whose multiples do no
    better), then refined on the per-phase misfit.  Returns P, its misfit,
    the despiked series xm and the active span (a, b)."""
    from scipy.ndimage import median_filter
    xm = median_filter(_clean(cx), 5, mode="nearest")
    a, b = _active(xm)
    pmax = max(pmin + 1, (b - a) // 4)
    Ps = np.arange(pmin, pmax)
    adj = np.array([_misfit_adj(xm, a, b, P) for P in Ps])
    if not np.isfinite(adj).any():
        raise ValueError("too few frames to fold into rows")
    i0 = int(np.nanargmin(adj))
    P0, m0 = int(Ps[i0]), float(adj[i0])
    # A multiple won: take the period.  Generous (3x): a true sub-period of
    # a sawtooth disagrees by half the descan between neighbours (tens of
    # times the noise), while real descans can carry a weak two-row pattern
    # (one dataset: 2.3x better at two rows) -- the fractional period is
    # searched because a whole number of frames drifts.
    for m in range(8, 1, -1):
        q = P0 / m
        if q < pmin:
            continue
        cand = [(_misfit_adj(xm, a, b, v), v)
                for v in np.arange(q - 2, q + 2 + 1e-9, 0.25) if v >= pmin]
        mq, v = min(cand)
        if mq <= 3.0 * m0 + 1e-9:
            P0, m0 = v, mq
            break
    # fine: the adjacent score is flat over a few frames; the per-phase
    # misfit is not
    m1, P = _refine(xm, a, b, P0, half=2.0, step=0.25)
    m1, P = _refine(xm, a, b, P, half=0.3, step=0.05)
    m_adj = min(m0, _misfit_adj(xm, a, b, P))
    # how much better the period folds than a typical length: ~1 for a
    # descan that does not repeat (compensated, or noise only)
    contrast = float(np.nanmedian(adj[np.isfinite(adj)]) / max(m_adj, 1e-12))
    return dict(P=float(P), misfit=float(m1), x0=_clean(cx), adj=m_adj,
                contrast=contrast, xm=xm, a=a, b=b)


def raster_from_profile(rp: dict) -> dict:
    """Flyback threshold, exact period, flyback position / width and a clean
    descan for the jump-based steps, from the period found by robust_period.

    The descan used downstream (``x``) is the despiked series median-
    filtered over ~P/3 frames: that keeps each flyback step where it is and
    removes excursions shorter than ~P/6 frames, so the largest steps left
    are the flybacks.  Their size sets the jump threshold (at most the usual
    10 px); their times give the period to a fraction of a frame; the row
    profile at that period gives the flyback width."""
    from scipy.ndimage import median_filter
    xm, a, b = rp["xm"], rp["a"], rp["b"]
    P0 = rp["P"]
    w = max(5, 2 * (int(P0) // 6) + 1)
    x = median_filter(xm, w, mode="nearest")
    d = np.diff(x, prepend=x[0])
    k = max(4, int((b - a) / P0))
    top = np.argsort(-np.abs(d))[:k]
    fsign = np.sign(np.median(np.sign(d[top]))) or 1.0
    s = -fsign                                       # ramp direction
    J = float(np.median(np.abs(d[top])))
    sig_d = 1.4826 * float(np.median(np.abs(np.diff(xm)
                                            - np.median(np.diff(xm)))))
    thr = float(np.clip(0.35 * J, max(4.0 * sig_d, 1.0), 10.0))
    P = P0
    try:
        fr = refine_period(x, int(round(P0)), jump_px=thr, ramp_sign=s)
        if fr is not None and abs(fr["P"] - P0) < 3 and fr["n_on"] >= 4:
            P = float(fr["P"])
    except Exception:
        pass
    L = int(np.floor(P))
    # where the clean descan steps back (the jump times refer to this) ...
    prof_c = np.median(_fold(x, a, b, P, demean=False), axis=0)
    d1 = np.diff(prof_c, append=prof_c[0])
    ret = (int(np.argmax(d1 * fsign)) + 1) % L
    # ... and which frames around it are off the row's ramp, on the RAW
    # descan (the median filters erase the frames in transit)
    # (excursions far beyond the descan -- the beam fit thrown onto a
    # sample feature -- are replaced by the clean descan first: being
    # one-sided they would bend the per-phase median)
    A = float(np.ptp(prof_c))
    x0 = rp["x0"].copy()
    far = np.abs(x0 - x) > max(1.5 * A, 3.0)
    x0[far] = x[far]
    prof = np.median(_fold(x0, a, b, P, demean=False), axis=0)
    u = (np.arange(L) - ret) % L
    sel = (u >= 0.3 * L) & (u < 0.9 * L)
    c = np.polyfit(u[sel], prof[sel], 1)
    res = prof - np.polyval(c, u)
    sr = 1.4826 * float(np.median(np.abs(res[sel] - np.median(res[sel]))))
    amp = abs(float(c[0])) * L
    off = np.abs(res) > max(4.0 * sr, 0.05 * amp)
    n_post = 0
    while n_post < L // 3 and off[(ret + n_post) % L]:
        n_post += 1
    n_pre = 0
    while n_pre < L // 6 and off[(ret - 1 - n_pre) % L]:
        n_pre += 1
    # one frame of margin on each side
    n_fly = int(min(n_pre + n_post + 2, L // 3))
    return dict(x=x, jump_px=thr, step_px=J, start_rel=-(n_pre + 1),
                n_flyback=n_fly, ret_phase=ret, ramp_sign=float(s), P=P)


def _raster_from_jumps(x, P: int, jump_px: float, start_rel: int,
                       n_flyback: int, ramp_sign: float = -1.0) -> dict:
    """find_raster's output for a known period and flyback width: the
    flyback block starts start_rel frames from the jump (<= 0)."""
    d = np.diff(x, prepend=x[0])
    ramp = float(np.median(d))
    jumps = np.flatnonzero(d * ramp_sign < -abs(jump_px))
    if len(jumps) < 4:
        raise ValueError(f"only {len(jumps)} flyback jumps found")
    cnt = np.bincount(jumps % P, minlength=P)
    k0 = int(np.argmax(cnt))
    fly_phase = int((k0 + start_rel) % P)
    n_flyback = int(min(max(n_flyback, 1), P - 1))
    f0_phase = int((fly_phase + n_flyback) % P)
    inwin = ((jumps - fly_phase) % P) < n_flyback
    idx = np.arange(len(x))
    return dict(period=int(P), n_scan=int(P - n_flyback),
                n_flyback=n_flyback, fly_phase=fly_phase, f0_phase=f0_phase,
                keep=((idx - f0_phase) % P) < (P - n_flyback),
                confidence=float(inwin.mean()), ramp_px=ramp,
                n_jumps=int(len(jumps)), jumps=jumps)


def detect_raster(sig: dict, n_rows: Optional[int] = None) -> dict:
    """Raster from the descan along whatever direction the scan puts it
    (descan_signal: detector x, y or a diagonal; ramp either way); the
    result's "descan_axis" says which."""
    s, ax = descan_signal(sig)
    # (the 2-D beam position travels along for the row-by-row placement)
    out = _detect_raster_1d(dict(sig, cx=s, cx2=sig["cx"],
                                 cy2=sig.get("cy")), n_rows)
    out["descan_axis"] = ax
    return out


def _detect_raster_1d(sig: dict, n_rows: Optional[int] = None) -> dict:
    """Full cellulose recipe on the signals from frame_signals.

    raster (period / flyback / phase) -> scan start (coherence) -> per-row
    slope check -> explicit frame_index (rows x n_scan).  If n_rows is not
    known (or cannot fit), the rows between the first and last flyback jump
    are kept.

    The jump recipe is tried first; if its period folds the descan clearly
    worse than the shape-based period (robust_period), the robust raster is
    used instead (rows longer than 160 frames, small descan, excursions).
    """
    try:
        ras = find_raster(sig["cx"])
    except ValueError:
        ras = None
    try:
        rp = robust_period(sig["cx"])
    except Exception:
        rp = None
    use_robust = False
    if rp is not None and np.isfinite(rp["misfit"]) and rp["contrast"] >= 3:
        # on the adjacent-row score: the per-phase one rewards any short
        # period on a straight ramp
        mA = (min(_misfit_adj(rp["xm"], rp["a"], rp["b"], q)
                  for q in (ras["period"] - 1, ras["period"],
                            ras["period"] + 1))
              if ras is not None else np.inf)
        use_robust = mA > 2.0 * rp["adj"] + 1e-9
        if ras is not None and not use_robust:
            # nearly the right period is not enough: one frame per row
            # off shears the map by a frame per row (the jump recipe's own
            # fractional refinement needs the >10 px jumps it may not
            # have).  Switch when the jump period would drift by more
            # than a quarter row over the scan AND folds worse.
            PA, PR = float(ras["period"]), rp["P"]
            rows = (rp["b"] - rp["a"]) / PR
            ratio = PR / PA
            multiple = round(ratio) >= 2 and abs(ratio - round(ratio)) < 0.02
            if (not multiple and abs(PA - PR) * rows > 0.25 * PR
                    and rp["misfit"] < _misfit(rp["xm"], rp["a"], rp["b"],
                                               PA)):
                use_robust = True
    if ras is None and not use_robust:
        raise ValueError("no raster: the descan neither jumps nor folds into "
                         "repeating rows - enter the grid by hand.")
    if not use_robust:
        out = _detect_from(sig, ras, n_rows, jump_px=10.0)
        out["method"] = "jumps"
        return _rows_if_jitter(out, sig, n_rows, 10.0, None)
    pr = raster_from_profile(rp)
    ras = _raster_from_jumps(pr["x"], int(round(pr["P"])), pr["jump_px"],
                             pr["start_rel"], pr["n_flyback"],
                             pr["ramp_sign"])
    out = _detect_from(dict(sig, cx=pr["x"], cx_raw=sig["cx"]), ras, n_rows,
                       jump_px=pr["jump_px"],
                       fly_override=(pr["start_rel"], pr["n_flyback"]),
                       ramp_sign=pr["ramp_sign"], frac_tol=2.0)
    out["method"] = "descan shape"
    out["jump_px"] = pr["jump_px"]
    return _rows_if_jitter(out, sig, n_rows, pr["jump_px"], pr["ramp_sign"])


def _rows_if_jitter(out, sig, n_rows, jump_px, ramp_sign):
    """The period result, or the row-by-row cut when the frames per row
    jitter by more than 2 frames (detect_raster_rows returns None else)."""
    try:
        if not ramp_sign:
            from scipy.ndimage import median_filter
            xm = median_filter(_clean(sig["cx"]), 5, mode="nearest")
            d = np.diff(xm, prepend=xm[0])
            ramp_sign = _jump_sign(d, jump_px, float(np.median(np.diff(
                _clean(sig["cx"])))))
        rr = detect_raster_rows(sig, float(out["period"]), ramp_sign,
                                jump_px, n_rows)
    except Exception:
        rr = None
    if rr is None:
        return out
    rr["jump_px"] = jump_px
    return rr


def _detect_from(sig: dict, ras: dict, n_rows: Optional[int],
                 jump_px: float = 10.0, fly_override=None,
                 ramp_sign=None, frac_tol=None) -> dict:
    cx, bf, tot = sig["cx"], sig["bf"], sig["tot"]
    N = len(cx)
    P, NS = ras["period"], ras["n_scan"]
    # a scan line need not last a whole number of frames: the jump times
    # give the period to a fraction of a frame; when the integer period
    # would drift too far (below) the fractional raster is used, otherwise
    # the integer recipe below, unchanged
    try:
        fr = refine_period(cx, P, jump_px=jump_px, ramp_sign=ramp_sign)
    except Exception:
        fr = None
    rows_hint = int(n_rows) if n_rows else max(1, (N - ras["f0_phase"]) // P)
    # switch only when the integer period would visibly shear the map: the
    # accumulated drift over the scan exceeds a quarter of a row (seen on one dataset:
    # 0.45 x 138 = 62 frames; the cellulose scans, validated with the
    # integer recipe: 0.125 x 50 = 6 frames -> unchanged)
    # (robust raster: frac_tol frames - its period is already exact).
    # Long rows: a quarter row let ~20 frames of drift through (rows of
    # 212.6 frames x 34 rows -> jagged edges), so at most 8 frames; the
    # cellulose scans drift 6 -> unchanged
    tol = min(0.25 * NS, 8.0) if frac_tol is None else frac_tol
    if (fr is not None and abs(fr["P"] - P) * rows_hint > tol
            and fr["n_on"] >= 0.3 * rows_hint):
        return detect_raster_fractional(sig, ras, fr, n_rows,
                                        jump_px=jump_px,
                                        fly_override=fly_override,
                                        ramp_sign=ramp_sign)
    frac = bf / np.maximum(tot, 1)
    rows_fit = (N - ras["f0_phase"]) // P
    # rows actually scanned: one per flyback jump, first to last (the
    # parked lead-in / tail have none) -- a better guess than every row
    # that fits, and the fallback when the entered Ny cannot fit
    jj = np.asarray(ras.get("jumps", []))
    jj = jj[((jj - ras["fly_phase"]) % P) < ras["n_flyback"]]
    rows_scan = (int(np.clip(round((jj[-1] - jj[0]) / P) + 1, 1, rows_fit))
                 if len(jj) >= 2 else rows_fit)
    ny_note = ""
    if n_rows and int(n_rows) > rows_fit:
        ny_note = (f"Ny = {int(n_rows)} does not fit: {N} frames hold at "
                   f"most {rows_fit} rows of {P}; the descan shows "
                   f"{rows_scan} scanned rows, used instead.")
        n_rows = rows_scan
    want = int(n_rows) if n_rows else rows_scan
    st = find_scan_start(frac, P, NS, want, phase=ras["f0_phase"])
    f0 = st["f0"]
    total = (N - f0) // P
    ok = row_quality(cx, f0, P, NS, total)
    if n_rows:
        # keep n_rows, skipping bad rows at the START (lead-in)
        start = 0
        while start < total and not ok[start]:
            start += 1
        if start + int(n_rows) > total:
            start = max(0, total - int(n_rows))
        rows = np.arange(start, start + int(n_rows))
    else:
        # every scanned row from the coherent start (the slope check is
        # only reported: a sample that throws the beam-centre fit onto a
        # reflection fails it on rows that are fine)
        rows = np.arange(0, min(want, total))
    fi = (f0 + rows[:, None] * P + np.arange(NS)[None, :]).astype(np.int64)
    # a confidence a handful of coincident jumps cannot fake: require about
    # one flyback jump per row before trusting the phase clustering
    n_jumps = int(ras.get("n_jumps", 0))
    enough = n_jumps >= 0.5 * max(1, rows_fit)
    return dict(period=P, n_scan=NS, n_flyback=ras["n_flyback"],
                fly_phase=ras["fly_phase"], f0=int(fi[0, 0]),
                n_rows=int(len(rows)), frame_index=fi,
                raster_conf=float(ras["confidence"]) if enough else 0.0,
                n_jumps=n_jumps, row_corr=st["row_corr"],
                start_margin=st["margin"],
                rows_rejected=int(len(rows) - ok[rows[rows < total]].sum()),
                ny_note=ny_note)


# ---------------------------------------------------------------------------
# Non-integer row period
# ---------------------------------------------------------------------------
def refine_period(centre_x, P0: int, jump_px: float = 10.0,
                  max_res: float = 1.5,
                  ramp_sign: Optional[float] = None) -> Optional[dict]:
    """Row period to a fraction of a frame, from the flyback jump times.

    A scan line need not last a whole number of frames (seen on one dataset: jumps every
    116 or 117 frames, 116.55 on average).  A fixed integer period then
    drifts by the difference every row - 0.45 frame x 138 rows = 62 frames,
    a sheared, wrapped map.  Single-frame spikes of the measured beam
    position (a frame where the disc fit fails) are removed with a 5-frame
    median first; then a line  t_jump = t0 + P * row  is fitted to the jump
    times by iterated least squares (outliers out).  Returns dict(P, t0,
    n_on) or None."""
    from scipy.ndimage import median_filter
    x = np.asarray(centre_x, dtype=np.float64)
    x = np.where(np.isfinite(x), x, np.nanmedian(x))
    xm = median_filter(x, 5, mode="nearest")
    d = np.diff(xm, prepend=xm[0])
    ramp = float(np.median(d))
    sgn = ramp_sign if ramp_sign else _jump_sign(d, jump_px, ramp)
    J = np.flatnonzero(d * sgn < -abs(jump_px))
    if len(J) < 4:
        return None
    ev = np.array([J[0]] + [j for a, j in zip(J[:-1], J[1:]) if j - a > 1],
                  dtype=float)
    g = np.diff(ev)
    near = g[np.abs(g - P0) <= 2]
    best = None
    for Pi in {float(P0), float(near.mean()) if len(near) else float(P0)}:
        cnt = []
        for k0 in range(len(ev)):
            n = np.rint((ev - ev[k0]) / Pi)
            cnt.append(int((np.abs(ev - ev[k0] - n * Pi) <= 2).sum()))
        k0 = int(np.argmax(cnt))
        Pk, a = Pi, 0.0
        for tol in (2.0, max_res, max_res, max_res):
            n = np.rint((ev - ev[k0] - a) / Pk)
            ok = np.abs(ev - ev[k0] - a - n * Pk) <= tol
            if ok.sum() < 4:
                break
            A = np.vstack([n[ok], np.ones(int(ok.sum()))]).T
            (Pk, a), *_ = np.linalg.lstsq(A, ev[ok] - ev[k0], rcond=None)
        n = np.rint((ev - ev[k0] - a) / Pk)
        ok = np.abs(ev - ev[k0] - a - n * Pk) <= max_res
        cand = dict(P=float(Pk), t0=float(ev[k0] + a), n_on=int(ok.sum()))
        if best is None or cand["n_on"] > best["n_on"]:
            best = cand
    return best


def detect_raster_fractional(sig: dict, ras: dict, fr: dict,
                             n_rows: Optional[int] = None,
                             jump_px: float = 10.0, fly_override=None,
                             ramp_sign: Optional[float] = None) -> dict:
    """detect_raster for a NON-INTEGER row period fr["P"]: row r starts at
    round(F0 + r * P).  The flyback block and scan start are found as in the
    integer recipe, but with the jump phases taken relative to the fitted
    fractional grid (on an integer grid they smear over 2-3 phases)."""
    cx, bf, tot = sig["cx"], sig["bf"], sig["tot"]
    x = np.asarray(cx, dtype=np.float64)
    x = np.where(np.isfinite(x), x, np.nanmedian(x))
    N = len(x)
    Pf, t0 = fr["P"], fr["t0"]
    Pc = int(np.ceil(Pf))
    d = np.diff(x, prepend=x[0])
    ramp = float(np.median(d))
    sgn = ramp_sign if ramp_sign else _jump_sign(d, jump_px, ramp)
    jumps = np.flatnonzero(d * sgn < -abs(jump_px))
    ph = np.floor(np.mod(jumps - t0, Pf)).astype(int) % Pc
    cnt = np.bincount(ph, minlength=Pc)
    # flyback width: as find_raster (phases carrying a real share of the
    # peak, + 2 settle frames)
    peak = int(cnt.max())
    hot = cnt >= max(0.25 * peak, 2)
    k0 = int(np.argmax(cnt))
    lo = hi = k0
    while hot[(lo - 1) % Pc] and (k0 - lo) < Pc // 2:
        lo -= 1
    while hot[(hi + 1) % Pc] and (hi - k0) < Pc // 2:
        hi += 1
    n_fly = int(min(max((hi - lo + 1) + 2, 1), Pc - 1))
    start, best = 0, -1
    for k in range(Pc):
        w = sum(cnt[(k + j) % Pc] for j in range(n_fly))
        if w > best:
            best, start = w, k
    if fly_override is not None:
        # robust raster: the block starts n_pre frames before the return
        # (the jump lattice t0), width from the row profile
        start, n_fly = int(fly_override[0]), int(fly_override[1])
    delta = start + n_fly                    # scan starts after the block
    n_scan = int(np.floor(Pf)) - n_fly
    # all candidate rows: starts round(t0 + delta + r P) inside the series
    r_lo = int(np.ceil((0 - (t0 + delta)) / Pf))
    r_hi = int(np.floor((N - n_scan - (t0 + delta)) / Pf))
    rr = np.arange(r_lo, r_hi + 1)
    F = t0 + delta + rr * Pf
    starts = np.rint(F).astype(np.int64)
    total = len(starts)
    frac = np.asarray(bf, float) / np.maximum(np.asarray(tot, float), 1)
    if n_rows:
        want = int(n_rows)
    else:
        # rows actually scanned: one per flyback jump on the fitted lattice,
        # first to last (the parked lead-in / tail have none), as the
        # integer recipe does
        # (robust raster: its x is median-filtered over ~P/3 frames, which
        # erases the last flyback when the beam parks soon after it - count
        # on the raw series, 5-frame median, instead)
        jc = jumps
        if sig.get("cx_raw") is not None:
            from scipy.ndimage import median_filter
            xr = np.asarray(sig["cx_raw"], dtype=np.float64)
            xr = median_filter(np.where(np.isfinite(xr), xr, np.nanmedian(xr)),
                               5, mode="nearest")
            dr = np.diff(xr, prepend=xr[0])
            jc = np.flatnonzero(dr * sgn < -abs(jump_px))
        kk = np.rint((jc - t0) / Pf)
        on = np.abs(jc - t0 - kk * Pf) <= 2
        want = (int(kk[on].max() - kk[on].min()) + 1 if on.sum() >= 2
                else total)
    want = min(want, total)
    # per-row slope check, scan start by row coherence (as find_scan_start)
    t = np.arange(n_scan)
    okrow = np.zeros(total, bool)
    for i, s0 in enumerate(starts):
        seg = x[s0:s0 + n_scan]
        a = np.polyfit(t, seg, 1)
        okrow[i] = float((seg - np.polyval(a, t)).std()) < 2.0
    G = np.stack([frac[s0:s0 + n_scan] for s0 in starts])
    cc = np.array([np.corrcoef(G[i], G[i + 1])[0, 1]
                   for i in range(total - 1)])
    cc = np.where(np.isfinite(cc), cc, np.nan)
    best_k, best_sc, scores = 0, -np.inf, []
    for k in range(0, total - want + 1):
        seg = cc[k:k + want - 1]
        sc = float(np.nanmean(seg)) if np.isfinite(seg).any() else -np.inf
        scores.append(sc)
        if sc > best_sc:
            best_sc, best_k = sc, k
    sc_ok = np.asarray([v for v in scores if np.isfinite(v)])
    rows = slice(best_k, best_k + want)
    st = starts[rows]
    fi = (st[:, None] + np.arange(n_scan)[None, :]).astype(np.int64)
    return dict(period=float(Pf), n_scan=int(n_scan), n_flyback=int(n_fly),
                fly_phase=int(start), f0=float(F[best_k]),
                n_rows=int(want), frame_index=fi,
                raster_conf=float(min(1.0, fr["n_on"] / max(want, 1))),
                n_jumps=int(ras.get("n_jumps", 0)), row_corr=best_sc,
                start_margin=(float(best_sc - np.median(sc_ok))
                              if sc_ok.size else 0.0),
                rows_rejected=int(want - okrow[rows].sum()),
                fractional=True)


# ---------------------------------------------------------------------------
# Rows of varying length (the detector frame count per scan line jitters)
# ---------------------------------------------------------------------------
def detect_raster_rows(sig: dict, P0: float, ramp_sign: float,
                       jump_px: float, n_rows: Optional[int] = None,
                       min_jitter: float = 2.0) -> Optional[dict]:
    """Each row cut at its OWN flyback jumps.

    Seen on one dataset: every row covers the same descan
    but holds 200..224 frames - the frames per scan line jitter, so no single
    period (integer or fractional) fits and the rows slide by up to ~20
    frames: jagged edges.  Here each row runs from the end of one flyback to
    the start of the next, and its L_r frames are resampled to a common
    n_scan columns by time within the row (the descan is linear within a
    row): column c = frame start_r + floor((c + 0.5) L_r / n_scan).

    Returns None when the rows are regular (jump-to-jump spread below
    min_jitter frames): the period recipes are exact there."""
    from scipy.ndimage import median_filter
    x = _clean(sig["cx"])
    N = len(x)
    sgn = float(ramp_sign) if ramp_sign else -1.0
    xm = median_filter(x, 5, mode="nearest")
    d = np.diff(xm, prepend=xm[0])
    thr = 0.5 * abs(jump_px)
    J = np.flatnonzero(d * sgn < -thr)
    if len(J) < 6:
        return None
    # one event per flyback (a jump may take two frames)
    grp = np.split(J, np.flatnonzero(np.diff(J) > 3) + 1)
    ev = np.array([g[0] for g in grp])
    pre = np.array([np.median(xm[max(0, e - 8):max(1, e - 2)]) for e in ev])
    post = np.array([np.median(xm[min(N - 1, e + 3):min(N, e + 9)])
                     for e in ev])
    size = (post - pre) * (-sgn)
    A = float(np.median(size[(size > abs(jump_px)) & (size < 4 * abs(jump_px))])
              if ((size > abs(jump_px)) & (size < 4 * abs(jump_px))).sum() >= 4
              else np.median(size))
    if not np.isfinite(A) or A <= 0:
        return None
    good = (size > 0.6 * A) & (size < 2.0 * A)
    if good.sum() < 4:
        return None
    E = float(np.median(pre[good]))            # ramp end level
    S = float(np.median(post[good]))           # ramp start level
    tl = max(0.25 * A, 1.0)
    # closes the row before it: from the end level, a jump of about one
    # descan (the beam may park right after the last row: peak, not plateau)
    peak = np.array([np.max((xm[e:e + 3] - p) * (-sgn)) for e, p in zip(ev, pre)])
    is_end = (np.abs(pre - E) < tl) & (peak > 0.6 * A) & (peak < 3.0 * A)
    is_start = (size > 0.6 * A) & (np.abs(post - S) < tl)  # opens the next
    # flyback frames around a jump, from the jump-aligned profile
    st_ev = ev[is_start & is_end]
    if len(st_ev) < 4:
        return None
    K = 12
    W = np.stack([x[e - 3 * K:e + 3 * K] for e in st_ev
                  if e - 3 * K >= 0 and e + 3 * K <= N])
    prof = np.median(W, axis=0)
    k = np.arange(-3 * K, 3 * K)
    noise = 1.4826 * float(np.median(np.abs(np.diff(x) -
                                            np.median(np.diff(x))))) / np.sqrt(2)
    tol = max(4 * noise, 0.08 * A, 0.15)
    lb = (k >= -3 * K) & (k < -K)
    la = (k >= K) & (k < 3 * K)
    cb = np.polyfit(k[lb], prof[lb], 1); ca = np.polyfit(k[la], prof[la], 1)
    n_pre = 0
    while n_pre < K and abs(prof[3 * K - 1 - n_pre] -
                            np.polyval(cb, -1 - n_pre)) > tol:
        n_pre += 1
    n_post = 0
    while n_post < K and abs(prof[3 * K + n_post] -
                             np.polyval(ca, n_post)) > tol:
        n_post += 1
    # the ramp lines at the jump frame: where a row ends / the next starts
    E0, S0 = float(np.polyval(cb, 0)), float(np.polyval(ca, 0))
    n_pre += 1; n_post += 1                    # a settle frame either side
    # rows between consecutive (start, end) events
    rows = []                                   # (first frame, n frames)
    idx = np.flatnonzero(is_start | is_end)
    for i0, i1 in zip(idx[:-1], idx[1:]):
        if not (is_start[i0] and is_end[i1]):
            continue
        g = ev[i1] - ev[i0]
        m = int(round(g / P0))
        if m < 1 or abs(g - m * P0) > 0.3 * P0 or m > 3:
            continue
        for j in range(m):                      # a missed jump: split evenly
            a = int(round(ev[i0] + j * g / m)) + (n_post if j == 0 else 0)
            b = int(round(ev[i0] + (j + 1) * g / m)) - (n_pre if j == m - 1
                                                        else 0)
            rows.append((a, b - a))
    if len(rows) < 4:
        return None
    gaps = np.diff([r[0] for r in rows]).astype(float)
    gaps = gaps[np.abs(gaps - P0) < 0.3 * P0]
    jit = 1.4826 * float(np.median(np.abs(gaps - np.median(gaps))))
    if jit < min_jitter:
        return None
    Lmed = float(np.median([r[1] for r in rows]))
    Pm = Lmed + n_pre + n_post

    def _ramp_ok(a, L):
        # a straight ramp of the right direction and descan per frame
        if a < 0 or a + L > N or L < 0.7 * Lmed:
            return False
        seg = xm[a:a + L]; t = np.arange(L)
        # sample excursions (beam fit thrown off the disc) are not descan
        on = (seg > min(S, E) - tl) & (seg < max(S, E) + tl)
        if on.sum() < 0.6 * L:
            return False
        c = np.polyfit(t[on], seg[on], 1)
        seg, t = seg[on], t[on]
        amp = abs(c[0]) * L
        return (np.sign(c[0]) == sgn and 0.75 * A * L / Pm < amp
                < 1.3 * A * L / Pm
                and float(np.median(np.abs(seg - np.polyval(c, t)))) < tl)

    # the row before the first jump has no flyback to start from: it starts
    # where its ramp, extrapolated back, reaches the start level
    i_first = [i for i in np.flatnonzero(is_end) if ev[i] - n_pre <= rows[0][0]]
    e0 = ev[i_first[0]] if i_first else None
    if e0 is not None and not any(abs(r[0] + r[1] + n_pre - e0) <= 2
                                  for r in rows):
        b = e0 - n_pre
        seg_t = np.arange(b - int(0.6 * Lmed), b)
        if seg_t[0] >= 0:
            c = np.polyfit(seg_t, xm[seg_t], 1)
            if np.sign(c[0]) == sgn and c[0] != 0:
                t_s = int(np.ceil((S0 - c[1]) / c[0])) + n_post
                if _ramp_ok(t_s, b - t_s):
                    rows.insert(0, (t_s, b - t_s))
    # the row after the last jump: ends where its ramp reaches the end level
    i_last = [i for i in np.flatnonzero(is_start)
              if ev[i] + n_post >= rows[-1][0] + rows[-1][1]]
    if i_last:
        e1 = ev[i_last[-1]]
        a = e1 + n_post
        seg_t = np.arange(a, min(N, a + int(0.6 * Lmed)))
        if len(seg_t) > 10:
            c = np.polyfit(seg_t, xm[seg_t], 1)
            if np.sign(c[0]) == sgn and c[0] != 0:
                t_e = int(np.floor((E0 - c[1]) / c[0])) - n_pre
                if t_e <= N and _ramp_ok(a, t_e - a):
                    rows.append((a, t_e - a))
    # a row's first / last few frames off the descan band (the beam parked
    # or glitched next to a jump) are not scan pixels
    lo_b, hi_b = min(S0, E0) - tl, max(S0, E0) + tl
    off = lambda i: not (lo_b < x[i] < hi_b)
    trimmed = []
    for a, L in rows:
        for _ in range(5):
            if L > 1 and off(a):
                a += 1; L -= 1
            if L > 1 and off(a + L - 1):
                L -= 1
        trimmed.append((a, L))
    rows = trimmed
    starts = np.array([r[0] for r in rows], dtype=np.int64)
    lens = np.array([r[1] for r in rows], dtype=np.int64)
    # columns: (nearly) the shortest row, so a column is never a repeated
    # frame; longer rows skip a few (the extrapolated end rows not counted)
    ns = int(np.floor(np.percentile(lens[1:-1] if len(lens) > 4 else lens,
                                    5)))
    okrow = np.array([_ramp_ok(a, L) for a, L in rows])
    R = len(rows)
    frac = np.asarray(sig["bf"], float) / np.maximum(np.asarray(sig["tot"],
                                                                 float), 1)
    cols = (np.arange(ns) + 0.5) / ns
    fi_all = np.minimum(starts[:, None] + np.floor(cols[None, :] *
                                                   lens[:, None]),
                        N - 1).astype(np.int64)
    # Columns by the beam's own descan position, not by time: frames are
    # not evenly spaced in time within a row (seen on one dataset: bursts
    # of ~6 frames lost every ~30 frames, so time placement shifts every
    # column after a burst).  The beam moves along the fast-scan descan u
    # within a row and drifts along the slow-scan w from row to row; the
    # fast-scan position is the u component in the (u, w) basis, so the
    # slow drift (~0.6 px over that scan = 9 columns of shear if ignored)
    # cannot shear the map and the result does not depend on the scan
    # angle.  One start / end level for all rows keeps the real row-to-row
    # offsets (adjacent-row match 0.53, vs 0.26 by time).  Sample
    # excursions are replaced by the row's robust line; a row whose
    # mapping is implausible keeps the time placement.
    by_pos = np.zeros(len(starts), bool)
    X2 = sig.get("cx2", sig["cx"]); Y2 = sig.get("cy2", None)
    try:
        X2 = _clean(X2)
        Y2 = _clean(Y2) if Y2 is not None else np.zeros(N)
        fits = []
        for a, L in zip(starts, lens):
            t = np.arange(L); Pp = np.c_[X2[a:a + L], Y2[a:a + L]]
            bad = np.linalg.norm(Pp - np.median(Pp, 0), axis=1) > 0.6 * A
            ok_fit = True
            for _ in range(3):
                if (~bad).sum() < 0.5 * L:
                    ok_fit = False
                    break
                c0 = np.polyfit(t[~bad], Pp[~bad, 0], 1)
                c1 = np.polyfit(t[~bad], Pp[~bad, 1], 1)
                fit = np.c_[np.polyval(c0, t), np.polyval(c1, t)]
                bad = (np.linalg.norm(Pp - fit, axis=1)
                       > max(1.0, 0.08 * A))
            if not ok_fit or (~bad).sum() < 0.5 * L:
                fits.append(None)
                continue
            Pp[bad] = fit[bad]
            fits.append((Pp, np.array([c0[0], c1[0]]) * L, fit.mean(0)))
        good = [f for f in fits if f is not None]
        if len(good) >= 4:
            u = np.median([f[1] for f in good], axis=0)
            u = u / np.linalg.norm(u)
            ri = np.array([i for i, f in enumerate(fits) if f is not None])
            w = np.polyfit(ri, np.array([f[2] for f in good]), 1)[0]
            wn = float(np.linalg.norm(w))
            B = None
            if wn > 1e-9 and abs(np.dot(u, w / wn)) < 0.9:
                B = np.linalg.inv(np.c_[u, w / wn])
            coords = {}
            for i, f in enumerate(fits):
                if f is None:
                    continue
                q = (B @ f[0].T)[0] if B is not None else f[0] @ u
                coords[i] = median_filter(q, 3, mode="nearest")
            S_all = float(np.median([np.median(c[:4])
                                     for c in coords.values()]))
            E_all = float(np.median([np.median(c[-4:])
                                     for c in coords.values()]))
            if abs(S_all - E_all) > 0.5 * A:
                cc_ = np.arange(ns) + 0.5
                for i, q in coords.items():
                    L = int(lens[i]); t = np.arange(L)
                    col = np.maximum.accumulate((S_all - q) / (S_all - E_all)
                                                * ns)
                    if (np.abs(col - (t + 0.5) * ns / L).max() > 0.25 * ns
                            or col[-1] - col[0] < 0.7 * ns):
                        continue
                    j = np.clip(np.searchsorted(col, cc_), 1, L - 1)
                    j = np.where(np.abs(col[j - 1] - cc_)
                                 <= np.abs(col[j] - cc_), j - 1, j)
                    fi_all[i] = starts[i] + j
                    by_pos[i] = True
    except Exception:
        by_pos[:] = False
    G = frac[fi_all]
    cc = np.array([np.corrcoef(G[i], G[i + 1])[0, 1] for i in range(R - 1)])
    cc = np.where(np.isfinite(cc), cc, np.nan)
    ny_note = ""
    want = R
    if n_rows:
        if int(n_rows) <= R:
            want = int(n_rows)
        else:
            ny_note = (f"Ny = {int(n_rows)} but the descan shows {R} "
                       f"scanned rows - {R} used.")
    best_k, best_sc = 0, -np.inf
    for k0 in range(0, R - want + 1):
        seg = cc[k0:k0 + want - 1]
        sc = float(np.nanmean(seg)) if np.isfinite(seg).any() else -np.inf
        if sc > best_sc:
            best_sc, best_k = sc, k0
    sel = slice(best_k, best_k + want)
    starts, lens, fi = starts[sel], lens[sel], fi_all[sel]
    return dict(period=float(np.mean(lens) + n_pre + n_post),
                n_scan=ns, n_flyback=int(n_pre + n_post), fly_phase=0,
                f0=int(starts[0]), n_rows=int(want), frame_index=fi,
                starts=[int(v) for v in starts], lengths=[int(v) for v in lens],
                row_len=(int(lens.min()), int(lens.max())), jitter=jit,
                raster_conf=float(okrow[sel].mean()), n_jumps=int(len(ev)),
                row_corr=best_sc if np.isfinite(best_sc) else 0.0,
                start_margin=1.0,
                rows_rejected=int(want - okrow[sel].sum()),
                rows_by_position=int(by_pos[sel].sum()),
                ny_note=ny_note, method="row by row")
