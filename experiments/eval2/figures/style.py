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

Fix (2026-10-11): ARM_COLOR made solid (6-digit hex, no alpha) for every arm.
BOLT's navy and ORPT's red stayed fixed. The other 5 were set to the dataviz
skill's own validated reference-palette hues (references/palette.md's 8-slot
categorical set), non-blue/non-red slots: aqua, yellow, magenta, green,
violet.

UPDATE 2026-10-19 (cross-domain unification): that 2026-10-11 palette was
only ever applied on this (mol) branch -- main-orpt-peptide still carried the
pre-fix alpha palette, so OptFormer/MTBO/POGPE/SGPE/STBO rendered with
completely different hues across the mol vs. peptide paper figures. Taking
this branch's palette as canonical and porting it is the fix, but first
re-validated the 5 non-fixed anchors against a real published qualitative
palette (Paul Tol's "Muted", 9 colors) rather than just keeping the dataviz
skill's own picks -- a literal swap to Tol Muted was rejected: 2 of its 9
members (cyan, sand) fail this repo's own contrast-vs-white floor outright
(1.6-1.7:1 against the 3:1 minimum, i.e. nearly invisible on a white chart
surface) and a 3rd (teal) narrowly misses the chroma floor. The 5 Tol-Muted
members that DO clear this repo's lightness-band/chroma-floor/contrast
checks -- teal, olive, purple, green, wine -- replace the previous aqua/
yellow/magenta/green/violet picks below, chosen to also preserve each arm's
rough hue identity (STBO stays teal-ish, SGPE stays green, MTBO stays
yellow-ish via olive, POGPE stays magenta-ish via purple, OptFormer stays
purple-ish via wine). BOLT/ORPT are untouched.

figures/main_bo.py's _shade() (POGPE/SGPE's n_experts lightness ramp) was
also changed again: from a flat sRGB blend (whose equal numeric steps did
NOT correspond to equal perceived lightness -- the 3 POGPE/SGPE lines were
still hard to tell apart) to a blend in OKLab lightness, holding hue+chroma
fixed. See main_bo.py's _shade() docstring for the exact math.

Validated (adjacent pairs, light mode, dataviz skill's checks -- see
validate_palette.py): lightness band and normal-vision floor pass for all 7
anchor hues; BOLT's navy chroma is 0.09 (just under the 0.10 floor, i.e.
slightly closer to gray than the skill's floor -- left as explicit
instruction, not treated as a defect to silently correct). Full all-pairs
CVD separation across all 11 rendered lines (5 single-line arms + the two
3-line POGPE/SGPE families) is NOT achievable -- confirmed by brute-force
search over Tol-Muted assignments -- consistent with the dataviz skill's own
documented limit that its 8-hue default can't clear all-pairs past 3 slots
either. Legend-order adjacency is the realistic safety target; the legend
itself (always rendered, see place_legend()) covers the rest.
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

    # Baselines -- 5 of Paul Tol's "Muted" qualitative palette, picked for
    # clearing this repo's own lightness-band/chroma-floor/contrast checks
    # (2 Tol Muted members don't -- see this module's own docstring). All
    # solid -- see this module's own docstring for why alpha was dropped.
    "BOLT":      "#3C5488",  # unchanged (explicit instruction)
    "STBO":      "#44AA99",  # teal
    "MTBO":      "#999933",  # olive
    "POGPE":     "#AA4499",  # purple
    "SGPE":      "#117733",  # green
    "OptFormer": "#882255",  # wine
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
