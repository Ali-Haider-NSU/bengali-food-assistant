"""A2: build data/knowledge/dishes.json from the recipe sources in data/knowledge/dishes/*.md.

Each .md file has a front-matter block (id, names, servings, times, ...) and Bengali sections:
পরিচিতি, উপকরণ (one "- name | amount | unit | note" line per ingredient), প্রণালী (numbered),
টিপস, বিকল্প, সাধারণ ভুল. The .md files are the source of truth; dishes.json is generated.
"""
import json
import re
import sys
from pathlib import Path

DATA = Path("data")
SRC = DATA / "knowledge" / "dishes"
OUT = DATA / "knowledge" / "dishes.json"

SECTIONS = {"পরিচিতি": "intro", "উপকরণ": "ingredients", "প্রণালী": "steps",
            "টিপস": "tips", "বিকল্প": "substitutes", "সাধারণ ভুল": "common_mistakes"}
REQUIRED = ["intro", "ingredients", "steps"]
INT_FIELDS = {"servings", "prep_time_min", "cook_time_min"}

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
FRACTIONS = {"½": 0.5, "¼": 0.25, "¾": 0.75, "⅓": 1 / 3, "⅔": 2 / 3}


def parse_number(text: str):
    """'৩½' -> 3.5, '১/২' -> 0.5, '৩–৪' -> (3, 4). Returns (low, high) or None."""
    t = text.translate(BN_DIGITS).replace(" ", "")
    if not t:
        return None

    def one(s):
        frac = sum(v for k, v in FRACTIONS.items() if k in s)
        s = "".join(c for c in s if c not in FRACTIONS)
        if "/" in s:
            a, b = s.split("/", 1)
            return float(a) / float(b) + frac
        return (float(s) if s else 0.0) + frac

    try:
        parts = re.split(r"[–\-]", t)
        vals = [one(p) for p in parts if p]
        return (vals[0], vals[-1]) if vals else None
    except ValueError:
        return None


def parse_file(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
    if not m:
        raise ValueError("missing front matter (--- ... ---)")
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            k, v = k.strip(), v.strip()
            meta[k] = int(v.translate(BN_DIGITS)) if k in INT_FIELDS and v else (v or None)
    meta["reviewed"] = str(meta.get("reviewed", "false")).lower() == "true"
    # aliases: extra spellings for the resolver, comma separated ("pui shak, পুঁই শাক")
    meta["aliases"] = [a.strip() for a in (meta.get("aliases") or "").split(",") if a.strip()]

    rec = {**meta, **{f: [] for f in SECTIONS.values()}}
    rec["intro"] = ""
    section = None
    for line in m.group(2).splitlines():
        line = line.strip()
        if line.startswith("## "):
            section = SECTIONS.get(line[3:].strip())
            continue
        if not line or section is None:
            continue
        if section == "intro":
            rec["intro"] = (rec["intro"] + " " + line).strip()
        elif section == "ingredients" and line.startswith("-"):
            cells = [c.strip() for c in line[1:].split("|")] + ["", "", ""]
            name, amount, unit, note = cells[:4]
            qty = parse_number(amount)
            rec["ingredients"].append(dict(name=name, amount=amount, unit=unit, note=note,
                                           qty_min=qty[0] if qty else None,
                                           qty_max=qty[1] if qty else None))
        elif section == "steps":
            rec["steps"].append(re.sub(r"^\d+[.)]\s*", "", line))
        elif line.startswith("-"):
            rec[section].append(line[1:].strip())
    rec["reference_photos"] = []
    return rec


def main():
    labels = json.loads((DATA / "labels.json").read_text(encoding="utf-8"))
    dish_ids = set(labels.get("dish", {}))
    dishes, problems = {}, []
    for path in sorted(SRC.glob("*.md")):
        try:
            rec = parse_file(path)
        except Exception as e:
            problems.append(f"{path.name}: {e}")
            continue
        if rec.get("id") != path.stem:
            problems.append(f"{path.name}: id '{rec.get('id')}' differs from file name")
        in_labels = rec.get("id") in dish_ids
        hp = rec.get("has_photos")
        rec["has_photos"] = in_labels if hp is None else str(hp).lower() == "true"
        if rec["has_photos"] and not in_labels:
            problems.append(f"{path.name}: has_photos is true but '{rec.get('id')}' is not a dish in labels.json "
                            "(add photos + rebuild the dataset, or set has_photos: false)")
        for f in REQUIRED:
            if not rec.get(f):
                problems.append(f"{path.name}: section for '{f}' is empty")
        dishes[rec["id"]] = rec

    OUT.write_text(json.dumps(dishes, ensure_ascii=False, indent=2), encoding="utf-8")
    reviewed = sum(d["reviewed"] for d in dishes.values())
    text_only = sorted(k for k, d in dishes.items() if not d["has_photos"])
    print(f"{len(dishes)} recipes -> {OUT}  ({reviewed} reviewed)")
    print(f"  {len(dishes) - len(text_only)} with photos, {len(text_only)} text-only (has_photos: false)")
    missing = sorted(dish_ids - set(dishes))
    print(f"{len(missing)} dishes still without a recipe: {', '.join(missing)}")
    if problems:
        print("\nProblems:")
        for p in problems:
            print("  -", p)
        sys.exit(1)


if __name__ == "__main__":
    main()
