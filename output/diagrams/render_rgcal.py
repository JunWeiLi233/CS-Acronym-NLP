"""Render the RGCAL pipeline as SVG, PNG, and PDF using Matplotlib.

Run from the repository root with `python3 output/diagrams/render_rgcal.py`.
"""

from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image

TITLE = "Figure 1: Architecture of the RGCAL System"
DETECTORS = (
    ("Hybrid CRF", "Tags and marginals"),
    ("Regex", "Pattern-based pairs"),
    ("Schwartz-Hearst", "Character alignment"),
    ("Heuristic", "Acronym proposals"),
)
LINKING_STEPS = (
    ("Build candidate pairs", "Combine CRF spans and rule matches"),
    ("Score candidate pairs", "Logistic regression on CRF and rule features"),
    ("Keep hybrid CRF links", "Reserve their acronym and definition spans"),
    ("Recover missing links", "Require pair score > 0.35 and both spans free"),
)
DETECTION_STEPS = (
    ("Collect acronym proposals", "Pool token candidates from all four detectors"),
    ("Score proposed tokens", "Use one logistic classifier per proposing detector"),
    ("Select a detector per token", "Choose the detector with the highest score"),
    ("Apply the detector cutoff", "Require a score above cutoff at an unlinked token"),
)


def draw_pipeline():
    figure = plt.figure(figsize=(7.4, 4.25), facecolor="white")
    axes = figure.add_axes([0, 0, 1, 1], xlim=(0, 1100), ylim=(660, 42))
    axes.set_axis_off()

    def label(x, y, text, *, size=9, bold=False, align="center"):
        axes.text(
            x, y, text, ha=align, va="center", color="black", fontsize=size,
            weight="bold" if bold else "normal", zorder=3,
        )

    def box(x, y, width, height):
        axes.add_patch(Rectangle(
            (x, y), width, height, facecolor="none", edgecolor="black",
            linewidth=0.85, zorder=1,
        ))

    def line(*points):
        x, y = zip(*points, strict=True)
        axes.plot(x, y, color="black", linewidth=0.8, solid_capstyle="round", zorder=2)

    def arrow(start, end, *, dashed=False):
        axes.add_patch(FancyArrowPatch(
            start, end, arrowstyle="->,head_length=0.45,head_width=0.22",
            mutation_scale=8, color="black", linewidth=0.9,
            linestyle=(0, (2.6, 2.6)) if dashed else "solid", shrinkA=0, shrinkB=0.8,
            zorder=2,
        ))

    def block(x, y, width, height, name, *details):
        box(x, y, width, height)
        size = 8.6 if width < 155 else 9.8
        cx = x + width / 2
        first = y + height / 2 - 8.5 * len(details)
        label(cx, first, name, size=size, bold=True)
        for index, detail in enumerate(details, start=1):
            label(cx, first + 17 * index, detail, size=7.9 if width < 155 else 8.6)

    def lane(x, name, stages):
        width, first_row, row_step = 482, 243, 52
        mid = x + width / 2
        label(x, 219, name, size=11.2, bold=True, align="left")
        box(x, 231, width, 225)
        line((mid, 231), (mid, first_row))
        for index, (title, detail) in enumerate(stages):
            top = first_row + index * row_step
            block(x + 36, top, width - 72, 42, title, detail)
            if index < len(stages) - 1:
                arrow((mid, top + 42), (mid, top + row_step))

    left, right = 273, 827
    block(32, 116, 112, 36, "Input text")
    arrow((144, 134), (181, 134))
    block(181, 102, 183, 64, "Tokenizer", "Tokens and offsets")
    arrow((364, 134), (419, 134))

    label(419, 70, "Detector evidence", size=11.2, bold=True, align="left")
    box(419, 82, 649, 95)
    for index, (name, detail) in enumerate(DETECTORS):
        block(434 + index * 157, 103, 148, 54, name, detail)
    line((743.5, 177), (743.5, 201))
    line((left, 201), (right, 201))
    arrow((left, 201), (left, 231))
    arrow((right, 201), (right, 231))

    lane(32, "Definition linking", LINKING_STEPS)
    lane(586, "Acronym detection", DETECTION_STEPS)
    label(550, 402, "Protect\nspans", size=7.7)
    arrow((478, 426), (622, 426), dashed=True)

    line((left, 456), (left, 482), (914, 482))
    line((right, 456), (right, 482))
    arrow((914, 482), (914, 516))
    block(760, 516, 308, 98, "Boundary candidates",
          "Extend parenthetical definitions left", "POS tags and character alignment")
    arrow((760, 565), (713, 565))
    block(409, 516, 304, 98, "Boundary correction",
          "Score > 0.90 and no span conflicts", "Keep the original span if rejected")
    arrow((409, 565), (362, 565))
    box(32, 516, 330, 98)
    label(197, 538, "Annotated output", size=10, bold=True)
    block(48, 552, 140, 28, "Acronym spans")
    block(206, 552, 140, 28, "Definition links")
    label(197, 596, "Offsets and detector sources", size=8.6)
    label(550, 638, TITLE, size=12)
    return figure


def main():
    diagrams = Path(__file__).resolve().parent
    pdf = diagrams.parent / "pdf"
    pdf.mkdir(exist_ok=True)
    with plt.rc_context({
        "font.family": "STIXGeneral",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "rgcal-architecture",
    }):
        figure = draw_pipeline()
        svg = diagrams / "rgcal-architecture.svg"
        figure.savefig(svg, metadata={"Title": TITLE, "Date": None})
        lines = svg.read_text(encoding="utf-8").splitlines()
        svg.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
        with BytesIO() as buffer:
            figure.savefig(buffer, format="png", dpi=450)
            buffer.seek(0)
            with Image.open(buffer) as raster:
                raster.convert("1", dither=Image.Dither.NONE).save(
                    diagrams / "rgcal-architecture.png", dpi=(450, 450),
                )
        figure.savefig(pdf / "rgcal-architecture.pdf", metadata={"Title": TITLE, "CreationDate": None})
        plt.close(figure)


if __name__ == "__main__":
    main()
