"""Find pages where Docling reads the columns of the rulebook in the wrong order.

A page is cut into horizontal bands by the elements that span the whole width
(e.g. a big title). Inside a band, the reading order must go through the columns
from left to right. A step back to an earlier column (e.g. 3 -> 1) is a
reading-order error.

The columns of the rulebook do not have the same width, so they are not found by
cutting the page in thirds: the elements of a column (titles, text, summary
boxes) start at about the same left edge, so the left edges of a page are grouped,
and a gap of more than COLUMN_GAP between two left edges starts a new column.
"""

from bisect import bisect_right
from dataclasses import dataclass
from itertools import pairwise

from docling_core.types.doc import (
    ContentLayer,
    DocItem,
    DoclingDocument,
    GroupItem,
    PictureItem,
)

SPANNING_WIDTH = 0.6  # an element wider than 60% of the page spans the columns
COLUMN_GAP = 40  # points (1/72 inch); the narrowest column is about 130 points wide


@dataclass
class Unit:
    """A top-level element of the document body, kept as a whole (e.g. a list)."""

    ref: str  # e.g. "#/texts/12": position of the element in the Docling JSON
    page: int
    left: float  # coordinates with the origin at the top-left corner of the page,
    top: float  # so that "top" grows when going down the page
    right: float
    bottom: float
    label: str
    text: str  # beginning of the text, to recognise the element in a report

    @property
    def width(self) -> float:
        return self.right - self.left


@dataclass
class Jump:
    """Two consecutive elements of a band where the order goes back to an earlier column."""

    page: int
    band: int
    before: Unit
    after: Unit
    before_column: int
    after_column: int


def _boxes(doc: DoclingDocument, item) -> list:
    """Bounding boxes of an element and of everything it contains, with their page."""
    boxes = [(p.page_no, p.bbox) for p in getattr(item, "prov", [])]
    for child in getattr(item, "children", []):
        boxes += _boxes(doc, child.resolve(doc))
    return boxes


def _text(doc: DoclingDocument, item) -> str:
    if isinstance(item, GroupItem):
        texts = [_text(doc, child.resolve(doc)) for child in item.children]
        return " | ".join(t for t in texts if t)
    return getattr(item, "text", "") or ""


def body_units(doc: DoclingDocument) -> list[Unit]:
    """The top-level elements of the body, in Docling's reading order.

    Page headers and footers (the "furniture" layer) are left out, and so are
    pictures that contain no text (decorations): they produce no chunk text.
    """
    units = []
    for ref in doc.body.children:
        item = ref.resolve(doc)
        if isinstance(item, DocItem) and item.content_layer != ContentLayer.BODY:
            continue
        if isinstance(item, PictureItem) and not item.children:
            continue
        boxes = _boxes(doc, item)
        if not boxes:
            continue
        page = boxes[0][0]  # no element of this document spans two pages
        height = doc.pages[page].size.height
        top_left = [b.to_top_left_origin(height) for p, b in boxes if p == page]
        units.append(
            Unit(
                ref=ref.cref,
                page=page,
                left=min(b.l for b in top_left),
                top=min(b.t for b in top_left),
                right=max(b.r for b in top_left),
                bottom=max(b.b for b in top_left),
                label=getattr(item, "label", "group"),
                text=_text(doc, item)[:60],
            )
        )
    return units


def columns(units: list[Unit]) -> dict[str, int]:
    """Column number (0 = leftmost) of each element of a page, from its left edge."""
    lefts = sorted({unit.left for unit in units})
    starts = [lefts[0]]  # left edge where each column starts
    for previous, left in pairwise(lefts):
        if left - previous > COLUMN_GAP:
            starts.append(left)
    return {unit.ref: bisect_right(starts, unit.left) - 1 for unit in units}


def find_jumps(doc: DoclingDocument) -> list[Jump]:
    """Every place where the reading order goes back to an earlier column inside a band."""
    by_page: dict[int, list[Unit]] = {}
    for unit in body_units(doc):
        by_page.setdefault(unit.page, []).append(unit)

    jumps = []
    for page, units in sorted(by_page.items()):
        width = doc.pages[page].size.width
        spanning = [u for u in units if u.width > SPANNING_WIDTH * width]
        # The top of each spanning element starts a new band
        cuts = sorted(u.top for u in spanning)
        bands: dict[int, list[Unit]] = {}
        for unit in units:  # still in reading order
            if unit not in spanning:
                bands.setdefault(bisect_right(cuts, unit.top), []).append(unit)
        for band, band_units in bands.items():
            column_of = columns(band_units)
            for before, after in pairwise(band_units):
                before_column, after_column = (
                    column_of[before.ref],
                    column_of[after.ref],
                )
                if after_column < before_column:
                    jumps.append(
                        Jump(page, band, before, after, before_column, after_column)
                    )
    return jumps


def _reading_key(units: list[Unit], width: float) -> dict[str, tuple]:
    """Sort key of each element of a page: band, then column, then from top to bottom."""
    spanning = [u for u in units if u.width > SPANNING_WIDTH * width]
    cuts = sorted(u.top for u in spanning)
    bands: dict[int, list[Unit]] = {}
    for unit in units:
        if unit not in spanning:
            bands.setdefault(bisect_right(cuts, unit.top), []).append(unit)
    # A spanning element comes first in the band that it starts (column -1)
    keys = {u.ref: (bisect_right(cuts, u.top), -1, u.top) for u in spanning}
    for band, band_units in bands.items():
        column_of = columns(band_units)
        for unit in band_units:
            keys[unit.ref] = (band, column_of[unit.ref], unit.top)
    return keys


def fix_reading_order(doc: DoclingDocument) -> list[int]:
    """Re-order, in memory, the pages where find_jumps finds an error. Returns their numbers.

    On each of these pages, the checked elements are sorted by band, column and
    vertical position, and put back into the places they had in doc.body.children:
    page headers, footers and decorations do not move.
    """
    pages = sorted({jump.page for jump in find_jumps(doc)})
    position = {ref.cref: i for i, ref in enumerate(doc.body.children)}
    units = body_units(doc)
    for page in pages:
        page_units = [u for u in units if u.page == page]
        keys = _reading_key(page_units, doc.pages[page].size.width)
        places = sorted(position[u.ref] for u in page_units)
        refs = [doc.body.children[i] for i in places]
        refs.sort(key=lambda ref: keys[ref.cref])
        for place, ref in zip(places, refs, strict=True):
            doc.body.children[place] = ref
    return pages
