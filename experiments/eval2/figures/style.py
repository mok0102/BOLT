"""Shared visual style for experiments/eval2/'s figure generators.

Color convention: every arm this package ever plots gets ONE color, fixed
here, not assigned dynamically by first-appearance order. That's the whole
point -- BOLT/MTBO/etc. must look identical in fig:main-bo, fig:fewshot and
fig:scaling alike.

UPDATE 2026-10-11 (mol conversion): the previous npg-derived palette below
used an alpha=0.70 line color for every arm ("B2" hex suffix) plus, for the
POGPE/SGPE T-indexed family in figures/main_bo.py's fig1b, an ADDITIONAL
alpha ramp (0.35-1.0) layered on top via _shade(). Validated with a Python
port of the dataviz skill's validate_palette.js (no node in this sandbox --
see runs/mol/_speed_probe/validate_palette.py), against the ACTUAL rendered
colors (alpha-composited over the white chart surface, since that's what a
reader sees): it FAILED hard -- 5 of 7 arms dropped below the chroma floor
(read as near-gray), and POGPE vs SGPE's normal-vision Delta E was 9.6,
under half the 15.0 hard floor (visually confirmed: the two 3-line pastel
families were nearly indistinguishable from each other and from MTBO/STBO
in a crowded fig1b with every baseline on screen at once).

Fix: ARM_COLOR is solid (6-digit hex, no alpha) for every arm now. BOLT's
navy and ORPT's red are unchanged (explicit instruction -- ORPT stays the
one reserved red/pink/red-orange hue, no baseline may use that family).
The other 5 are the dataviz skill's own validated reference-palette hues
(references/palette.md's 8-slot categorical set), picking the non-blue/
non-red slots so nothing competes with BOLT/ORPT: aqua, yellow, magenta,
green, violet. figures/main_bo.py's _shade() was changed from an alpha ramp
to a solid lightness tint (toward white, in sRGB) for the POGPE/SGPE
n_experts family, for the same reason: alpha below ~0.5 over an unknown
background is exactly what pushed the old palette below the chroma floor.

Validated (adjacent pairs, light mode, the dataviz skill's own classification
for line charts -- see validate_palette.py): lightness band and normal-vision
floor pass for all 7 anchor hues; BOLT's navy chroma is 0.09 (just under the
0.10 floor, i.e. slightly closer to gray than the skill's floor -- left as
explicit instruction, not treated as a defect to silently correct).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# ARM_COLOR: dict[str, str] = {
#     "BOLT": "#2a78d6",
#     "ORPT": "#e34948",
#     "ORPT-H0": "#e34948",
#     "ORPT-H1": "#e34948",
#     "ORPT-MI": "#e34948",
#     "STBO": "#1baf7a",
#     "MTBO": "#eda100",
#     "POGPE": "#4a3aa7",
#     "SGPE": "#17becf",
#     "OptFormer": "#6b4226",
#     "LLAMBO": "#7f7f7f",
# }

ARM_COLOR: dict[str, str] = {
    # Proposed -- red/coral family, reserved (no baseline may use it)
    "ORPT":      "#DC0000",
    "ORPT-H0":   "#F39B7F",
    "ORPT-H1":   "#DC0000",
    "ORPT-MI":   "#DC0000",

    # Baselines -- the dataviz skill's own validated reference-palette hues
    # (references/palette.md), non-blue/non-red slots only (blue stays clear
    # of BOLT's navy; red is ORPT's). All solid -- see this module's own
    # docstring for why alpha was dropped.
    "BOLT":      "#3C5488",  # unchanged (explicit instruction)
    "STBO":      "#1BAF7A",  # aqua
    "MTBO":      "#EDA100",  # yellow
    "POGPE":     "#E87BA4",  # magenta
    "SGPE":      "#008300",  # green
    "OptFormer": "#4A3AA7",  # violet
    "LLAMBO":    "#6F6F6F",  # unused for mol (no port); left as a plain grey
}
# Distinct linestyle per arm within the ORPT-H0/H1 ablation pair, since they
# share the "ORPT" red and only ever co-occur in ablation.py's own filtered
# view (never in main_bo.py/fewshot.py/scaling.py, which use paper_arm() to
# collapse both to plain "ORPT").
ABLATION_LINESTYLE: dict[str, str] = {
    "BOLT": "-",
    "ORPT-H0": "--",
    "ORPT-H1": "-",
}

GRID_COLOR = "#e1e0d9"
MUTED_TEXT = "#898781"

# Wide enough for a readable x-axis when composed at roughly full text-width
# in the paper (not squeezed into a half-column slot), at print DPI.
FIGSIZE = (4.4, 2.75)
DPI = 300
LINEWIDTH = 1.8
MARKERSIZE = 4.5


def arm_color(arm: str) -> str:
    """Every arm this package plots must be in ARM_COLOR -- fail loudly on
    an unknown arm rather than silently falling back to a first-appearance
    slot (that's exactly the inconsistency this module exists to prevent)."""
    try:
        return ARM_COLOR[arm]
    except KeyError as e:
        raise KeyError(
            f"arm {arm!r} has no fixed color in style.ARM_COLOR -- add one "
            "explicitly, don't let it fall back to a dynamic slot"
        ) from e


def apply_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": MUTED_TEXT,
            "axes.labelcolor": "#1a1a1a",
            "text.color": "#1a1a1a",
            "xtick.color": MUTED_TEXT,
            "ytick.color": MUTED_TEXT,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.6,
            "axes.grid": True,
            "axes.axisbelow": True,
            "figure.figsize": FIGSIZE,
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
            "legend.frameon": False,
        }
    )


def style_axis(ax) -> None:
    ax.grid(True, linewidth=0.6, color=GRID_COLOR)
    ax.set_axisbelow(True)


def place_legend(ax, handles=None, labels=None, fontsize=None) -> None:
    """The one fixed legend placement every module must use: outside the
    axes, upper-left anchored just past the right edge, so it never
    overlaps data regardless of curve shape. fontsize=None keeps
    rcParams["legend.fontsize"] (the shared default); pass an explicit size
    only for a figure with unusually many entries (see main_bo.py's fig1b)."""
    kwargs = dict(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, borderaxespad=0.0)
    if fontsize is not None:
        kwargs["fontsize"] = fontsize
    if handles is not None:
        ax.legend(handles, labels, **kwargs)
    else:
        ax.legend(**kwargs)


def savefig(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[eval2] wrote {path}")
    return path


def save_csv(df: pd.DataFrame, out_dir: Path, name: str) -> Path:
    """Write the exact rows a figure was plotted from, alongside its PNG
    (same stem, .csv extension) -- so a paper table can cite precise numbers
    without re-deriving them from the summary CSVs by hand."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"[eval2] wrote {path}")
    return path
