from pathlib import Path

from docling_core.types.doc import DoclingDocument

from raglab1.parser.reading_order import find_jumps, fix_reading_order


def main() -> None:
    doc = DoclingDocument.load_from_json(Path("data") / "processed" / "Core Rules.json")
    jumps = find_jumps(doc)

    pages = sorted({jump.page for jump in jumps})
    print(f"{len(pages)} pages with a reading-order error: {pages}")
    # The chunker re-orders these pages before chunking: check that nothing is left
    fix_reading_order(doc)
    left = sorted({jump.page for jump in find_jumps(doc)})
    print(f"After fix_reading_order: {len(left)} pages with an error {left}\n")
    for jump in jumps:
        print(
            f"p. {jump.page}, band {jump.band}: column {jump.before_column + 1} -> "
            f"{jump.after_column + 1}\n"
            f"    before: {jump.before.text!r}\n"
            f"    after:  {jump.after.text!r}"
        )


if __name__ == "__main__":
    main()
