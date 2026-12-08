"""Draw the reading order of some pages, to check the result of check_reading_order.py.

Each element of the body gets a box and its rank in Docling's reading order. The
colour is its column (red, blue, purple, orange from left to right); green boxes
span the page. Needs PyMuPDF, which is not a dependency of the project:

    uv run --with pymupdf python src/scripts/draw_reading_order.py 55 56
"""

import sys
from pathlib import Path

import pymupdf
from docling_core.types.doc import DoclingDocument

from raglab1.parser.reading_order import SPANNING_WIDTH, body_units, columns

COLOURS = [(1, 0, 0), (0, 0, 1), (0.8, 0, 0.8), (0.9, 0.5, 0)]
SPANNING_COLOUR = (0, 0.6, 0)
OUTPUT_DIR = Path("data") / "processed" / "reading_order"


def main() -> None:
    pages = [int(arg) for arg in sys.argv[1:]] or [55]
    doc = DoclingDocument.load_from_json(Path("data") / "processed" / "Core Rules.json")
    pdf = pymupdf.open(Path("data") / "raw" / "Core Rules.pdf")
    units = body_units(doc)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for page in pages:
        width = doc.pages[page].size.width
        page_units = [u for u in units if u.page == page]
        column_of = columns(
            [u for u in page_units if u.width <= SPANNING_WIDTH * width]
        )
        pdf_page = pdf[page - 1]  # PyMuPDF counts pages from 0
        for rank, unit in enumerate(page_units, 1):
            if unit.ref in column_of:
                colour = COLOURS[min(column_of[unit.ref], len(COLOURS) - 1)]
            else:
                colour = SPANNING_COLOUR
            box = pymupdf.Rect(unit.left, unit.top, unit.right, unit.bottom)
            pdf_page.draw_rect(box, color=colour, width=1.2)
            pdf_page.insert_text(
                (unit.left + 2, unit.top + 12), str(rank), fontsize=13, color=colour
            )
        path = OUTPUT_DIR / f"page_{page}.png"
        pdf_page.get_pixmap(dpi=100).save(path)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
