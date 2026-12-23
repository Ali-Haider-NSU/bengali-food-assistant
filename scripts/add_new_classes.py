"""Add the web-collected dishes (data/raw/new_dishes) as dataset classes.

    python -m scripts.add_new_classes            # dry run: shows what would change
    python -m scripts.add_new_classes --apply

1. appends one class_map.csv row per new dish (task=dish, action=keep), names from dishes.json
2. removes the 'has_photos: false' line from those recipe .md files (they now have photos)
Then run build_dataset, build_knowledge and build_ingredients again.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

DATA = Path("data")
MAP = DATA / "class_map.csv"
DISHES = DATA / "knowledge" / "dishes.json"
MD = DATA / "knowledge" / "dishes"
DATASET = "new_dishes"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    counts = Counter(r["source_class"] for r in csv.DictReader(open(DATA / "inventory.csv", encoding="utf-8"))
                     if r["dataset"] == DATASET and r["status"] == "ok")
    dishes = json.loads(DISHES.read_text(encoding="utf-8"))
    with open(MAP, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    existing_src = {r["source_class"] for r in rows}
    existing_ids = {(r["task"], r["id"]) for r in rows if r["action"] == "keep"}

    new_rows, problems = [], []
    for cls, n in sorted(counts.items()):
        if cls not in dishes:
            problems.append(f"{cls}: no recipe in dishes.json (folder name typo?)")
            continue
        if cls in existing_src:
            print(f"  skip {cls}: already in class_map.csv")
            continue
        if ("dish", cls) in existing_ids:
            problems.append(f"{cls}: id already used by another source class, check before merging")
            continue
        d = dishes[cls]
        new_rows.append({"task": "dish", "source_class": cls, "photos": n, "id": cls,
                         "name_en": d["name_en"], "name_bn": d["name_bn"], "action": "keep",
                         "note": "web photos, dedup + cross-class check" + (", small class" if n < 30 else "")})

    md_changes = [MD / f"{r['id']}.md" for r in new_rows
                  if "has_photos: false" in (MD / f"{r['id']}.md").read_text(encoding="utf-8")]

    for r in new_rows:
        print(f"  + {r['photos']:4}  {r['id']:24} {r['name_bn']}")
    print(f"\n{len(new_rows)} classes to add ({sum(r['photos'] for r in new_rows)} photos), "
          f"{len(md_changes)} recipe files to update")
    for p in problems:
        print("  ! " + p)
    if not a.apply:
        print("\ndry run: nothing written. Add --apply to write.")
        return

    with open(MAP, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows + new_rows)
    for p in md_changes:
        text = p.read_text(encoding="utf-8").replace("has_photos: false\n", "")
        p.write_text(text, encoding="utf-8")
    print(f"wrote {MAP} and updated {len(md_changes)} recipe files")


if __name__ == "__main__":
    main()
