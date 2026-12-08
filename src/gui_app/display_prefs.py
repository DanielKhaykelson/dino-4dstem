"""display_prefs.py — shared, live colour preferences for the GUI.

Two independent, app-wide choices:

  * **class-map palette** — a *categorical* colour set for cluster / class
    maps (tab10, tab20 + variants, ColorBrewer qualitative sets, glasbey,
    or the standard matplotlib cycle).
  * **diffraction colormap** — a *continuous* colormap for diffraction
    patterns / virtual images (gray, viridis, inferno, …).

Panels read the current choice through :func:`class_palette` /
:func:`get_diff_cmap_name`, and may :func:`subscribe` a redraw callback so
they recolour live the moment the user picks a different scheme.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgba

# Categorical options offered for CLASS MAPS.  "auto" = tab10 for ≤10
# classes else tab20 (the previous hard-coded behaviour).
CLASS_CMAPS = [
    "auto (tab10/tab20)", "tab10", "tab20", "tab20b", "tab20c",
    "Set1", "Set2", "Set3", "Paired", "Accent", "Dark2",
    "Pastel1", "Pastel2", "glasbey", "standard (C0–C9)",
]

# Continuous options offered for DIFFRACTION patterns / virtual images.
DIFF_CMAPS = [
    "gray", "gray_r", "viridis", "inferno", "magma", "plasma", "cividis",
    "turbo", "hot", "afmhot", "bone", "jet", "nipy_spectral",
]

_state = {"class": "auto (tab10/tab20)", "diff": "inferno"}
_subs: list = []


# ---- getters / setters -------------------------------------------------
def get_class_cmap_name() -> str:
    return _state["class"]


def get_diff_cmap_name() -> str:
    return _state["diff"]


def set_class_cmap_name(name: str) -> None:
    if name and name != _state["class"]:
        _state["class"] = name
        _notify()


def set_diff_cmap_name(name: str) -> None:
    if name and name != _state["diff"]:
        _state["diff"] = name
        _notify()


# ---- live-refresh pub/sub ---------------------------------------------
def subscribe(cb) -> None:
    """Register a no-arg callback fired whenever a colour scheme changes."""
    if cb not in _subs:
        _subs.append(cb)


def unsubscribe(cb) -> None:
    try:
        _subs.remove(cb)
    except ValueError:
        pass


def _notify() -> None:
    for cb in list(_subs):
        try:
            cb()
        except Exception:
            pass


# ---- palette construction ---------------------------------------------
def class_palette(K: int) -> ListedColormap:
    """A ListedColormap of K distinct colours for a class map of K classes,
    using the currently-selected categorical scheme.  Colours cycle if the
    scheme has fewer than K entries."""
    K = max(int(K), 1)
    name = _state["class"]
    if name.startswith("auto"):
        name = "tab20" if K > 10 else "tab10"
    if name.startswith("standard"):
        return ListedColormap([to_rgba(f"C{i % 10}") for i in range(K)])
    if name == "glasbey":
        try:
            import colorcet as cc
            g = cc.glasbey
            return ListedColormap([g[i % len(g)] for i in range(K)])
        except Exception:
            name = "tab20"
    cmap = plt.get_cmap(name)
    n = int(getattr(cmap, "N", 256))
    if n <= 32:                       # qualitative: index + cycle
        return ListedColormap([cmap(i % n) for i in range(K)])
    # continuous fallback: sample evenly
    return ListedColormap([cmap(i / max(K - 1, 1)) for i in range(K)])


# ---- scan pixel aspect --------------------------------------------------
# A scan need not have square pixels (rows farther apart than columns, e.g.
# a spectrum-image box of 2.2 : 1 holding 203 x 34 positions).  The user
# gives the pixel aspect (y step / x step) for the loaded scan; every map of
# that scan shape the GUI draws with the default aspect is then shown at
# its true proportions.  This is done once, here, by wrapping Axes.imshow:
# an image whose first two dimensions equal a registered scan shape, drawn
# without an explicit extent or a non-default aspect, gets
# aspect = y step / x step.  With nothing registered (aspect 1) nothing
# changes.
import weakref

import numpy as np
from matplotlib.axes import Axes

_aspects: dict = {}                  # (ny, nx) -> y step / x step
_axes_seen = weakref.WeakSet()       # axes that drew a default-aspect image
_orig_imshow = Axes.imshow


def get_scan_aspect(shape) -> float:
    return float(_aspects.get(tuple(int(v) for v in shape[:2]), 1.0))


def set_scan_aspect(shape, aspect: float, detector_shape=None) -> str:
    """Show maps of scan `shape` (ny, nx) with pixel aspect y/x = `aspect`.
    Returns "" on success, else why not (a scan shaped like the detector
    could not be told apart from diffraction patterns)."""
    shape = tuple(int(v) for v in shape[:2])
    a = float(aspect)
    if not np.isfinite(a) or a <= 0:
        return "the pixel aspect must be a positive number"
    if detector_shape is not None and tuple(
            int(v) for v in detector_shape[:2]) == shape and a != 1.0:
        return ("the scan has the same shape as the detector "
                f"{shape}, so maps cannot be told apart from patterns")
    if abs(a - 1.0) < 1e-9:
        _aspects.pop(shape, None)
    else:
        _aspects[shape] = a
    # images already on screen: re-aspect the axes that show this shape
    for ax in list(_axes_seen):
        try:
            if any(tuple(np.shape(im.get_array())[:2]) == shape
                   for im in ax.get_images()):
                ax.set_aspect(a)
                ax.figure.canvas.draw_idle()
        except Exception:
            pass
    _notify()
    return ""


def _imshow_with_scan_aspect(self, X, *args, **kw):
    try:
        if "extent" not in kw and kw.get("aspect", None) in (None, "equal"):
            _axes_seen.add(self)
            a = _aspects.get(tuple(np.shape(X)[:2])) if _aspects else None
            if a:
                kw["aspect"] = a
    except Exception:
        pass
    return _orig_imshow(self, X, *args, **kw)


if getattr(Axes.imshow, "__name__", "") != "_imshow_with_scan_aspect":
    Axes.imshow = _imshow_with_scan_aspect
