"""Shared style for all data figures (house style of the figures4papers scripts:
heavy left/bottom spines, large sans text, frameless legends, blue for the method of
interest, warm tones for contrasts, neutral gray for references). Canvases are 13 in
wide and are included at the 6.5 in text width, so 18 pt text prints at 9 pt.
Every mark carries a black edge."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

REV = Path(__file__).resolve().parents[2]
PALETTE = {
    "blue_main": "#0F4D92", "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B",
    "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
    "neutral": "#CFCECE", "gray_dark": "#767676", "highlight": "#FFD700",
    "teal": "#42949E", "violet": "#9A4D8E",
}
EDGE = "black"
FS = 18


def apply():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
        "font.size": FS, "axes.labelsize": FS + 2, "xtick.labelsize": FS, "ytick.labelsize": FS,
        "legend.fontsize": FS, "legend.frameon": False,
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 2.5,
        "xtick.major.width": 2.0, "ytick.major.width": 2.0, "xtick.major.size": 7, "ytick.major.size": 7,
        "xtick.minor.width": 1.2, "ytick.minor.width": 1.2, "xtick.minor.size": 4, "ytick.minor.size": 4,
        "hatch.linewidth": 1.5, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "mathtext.fontset": "dejavusans",
    })


def outline(extra=2.6):
    """Black edge around a colored line: draw a wider black stroke underneath."""
    return [pe.Stroke(linewidth=plt.rcParams["lines.linewidth"] + extra, foreground=EDGE), pe.Normal()]


def outlined(lw, extra=2.6):
    return [pe.Stroke(linewidth=lw + extra, foreground=EDGE), pe.Normal()]


def cli(desc):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--build", default=str(REV / "build"), help="output directory of build_paper.sh (generated statistics)")
    ap.add_argument("--out", default=str(REV / "paper" / "figures"))
    ap.add_argument("--png", default=None, help="optional directory for a PNG preview")
    return ap.parse_args()


def save(fig, args, name, pad=1.0, tight=True):
    if tight:
        fig.tight_layout(pad=pad)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    if args.png:
        Path(args.png).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(args.png) / f"{name}.png", dpi=110)
    plt.close(fig)
    print(f"wrote {out / (name + '.pdf')}")
