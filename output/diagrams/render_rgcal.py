"""Export the editable RGCAL SVG as a 450 DPI PNG and a vector PDF.

Requires Pillow and Playwright with Chromium installed.
Run with `python3 output/diagrams/render_rgcal.py`.
"""

from io import BytesIO
from math import ceil
from pathlib import Path
from xml.etree import ElementTree

from PIL import Image
from playwright.sync_api import sync_playwright

DPI = 450
CSS_DPI = 96
POINTS_PER_INCH = 72


def main():
    diagrams = Path(__file__).resolve().parent
    svg_path = diagrams / "rgcal-architecture.svg"
    pdf_path = diagrams.parent / "pdf" / svg_path.with_suffix(".pdf").name
    pdf_path.parent.mkdir(exist_ok=True)

    svg = svg_path.read_text(encoding="utf-8")
    _, _, width, height = map(float, ElementTree.fromstring(svg).attrib["viewBox"].split())
    html = (
        '<!doctype html><meta charset="utf-8"><style>'
        f"@page {{ size: {width:g}pt {height:g}pt; margin: 0; }}"
        "html, body { margin: 0; padding: 0; background: white; }"
        "svg { display: block; }</style>" + svg
    )
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(
            viewport={
                "width": ceil(width * CSS_DPI / POINTS_PER_INCH),
                "height": ceil(height * CSS_DPI / POINTS_PER_INCH),
            },
            device_scale_factor=DPI / CSS_DPI,
        )
        page.set_content(html)
        page.evaluate("document.fonts.ready.then(() => true)")
        raster = page.locator("svg").screenshot(animations="disabled")
        page.pdf(path=pdf_path, prefer_css_page_size=True, print_background=True)
        browser.close()

    with Image.open(BytesIO(raster)) as image:
        image.convert("1", dither=Image.Dither.NONE).save(
            svg_path.with_suffix(".png"), dpi=(DPI, DPI),
        )


if __name__ == "__main__":
    main()
