"""Compile data/knowledge/ingredients/*.md into data/knowledge/ingredients.json.

    python -m scripts.build_ingredients

Each .md file: front matter between --- lines, then Bengali sections (## বর্ণনা, ## স্বাদ, ...).
`used_in` is computed here by searching every recipe in dishes.json for the ingredient's
`match` names, so it stays correct when recipes are added or changed.
"""
import json
import re
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
SRC = DATA / "knowledge" / "ingredients"
OUT = DATA / "knowledge" / "ingredients.json"
DISHES = DATA / "knowledge" / "dishes.json"

# heading -> (json field, is_list)
SECTIONS = {"বর্ণনা": ("description", False), "স্বাদ": ("taste", False), "ব্যবহার": ("uses", True),
            "পরিমাণ": ("how_much", False), "বিকল্প": ("substitutes", True), "সংরক্ষণ": ("storage", False),
            "কেনার টিপস": ("buying_tips", False), "সাধারণ ভুল": ("common_mistakes", True)}
REQUIRED = ["description", "uses"]
LIST_META = {"related", "match", "aliases", "part_of"}
BN = "ঀ-৿"                       # Bengali block: used as a word boundary


def parse_file(path: Path) -> dict:
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", path.read_text(encoding="utf-8"), re.S)
    if not m:
        raise ValueError("missing front matter (--- ... ---)")
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = (s.strip() for s in line.split(":", 1))
            meta[k] = [x.strip() for x in v.split(",") if x.strip()] if k in LIST_META else (v or None)
    for k in LIST_META:
        meta.setdefault(k, [])
    meta["reviewed"] = str(meta.get("reviewed", "false")).lower() == "true"

    rec = {**meta, **{f: ([] if is_list else "") for f, is_list in SECTIONS.values()}}
    field, is_list = None, False
    for line in m.group(2).splitlines():
        line = line.strip()
        if line.startswith("## "):
            head = line[3:].strip()
            if head not in SECTIONS:
                raise ValueError(f"unknown section '## {head}'")
            field, is_list = SECTIONS[head]
        elif line and field:
            if is_list:
                rec[field].append(re.sub(r"^[-*]\s*", "", line))
            else:
                rec[field] = (rec[field] + " " + line).strip()
    return rec


def find_used_in(terms: list[str], dishes: dict) -> list[str]:
    """Dish ids whose ingredient list mentions any of the terms as a whole Bengali word."""
    pats = [re.compile(rf"(?<![{BN}]){re.escape(t)}(?![{BN}])") for t in terms]
    hits = []
    for did, d in dishes.items():
        text = " | ".join(f"{i['name']} {i.get('note', '')}" for i in d.get("ingredients", []))
        if any(p.search(text) for p in pats):
            hits.append(did)
    return sorted(hits)


def main():
    labels = json.loads((DATA / "labels.json").read_text(encoding="utf-8"))
    ing_ids = set(labels.get("ingredient", {}))
    dishes = json.loads(DISHES.read_text(encoding="utf-8")) if DISHES.exists() else {}
    if not dishes:
        print("warning: dishes.json not found, run scripts.build_knowledge first (used_in will be empty)")

    items, problems = {}, []
    for path in sorted(SRC.glob("*.md")):
        try:
            rec = parse_file(path)
        except Exception as e:
            problems.append(f"{path.name}: {e}")
            continue
        cid = rec.get("id")
        if cid != path.stem:
            problems.append(f"{path.name}: id '{cid}' differs from file name")
        hp = rec.get("has_photos")
        rec["has_photos"] = (cid in ing_ids) if hp is None else str(hp).lower() == "true"
        if rec["has_photos"] and cid not in ing_ids:
            problems.append(f"{path.name}: has_photos is true but '{cid}' is not an ingredient in labels.json")
        for f in REQUIRED:
            if not rec.get(f):
                problems.append(f"{path.name}: section for '{f}' is empty")
        terms = rec["match"] or [re.sub(r"\s*\(.*?\)", "", rec.get("name_bn") or "")]
        rec["used_in"] = find_used_in([t for t in terms if t], dishes)
        items[cid] = rec

    # a spice inside a mix (part_of: panch_phoron / garam_masala) is also used in that mix's dishes
    for rec in items.values():
        for mix in rec["part_of"]:
            if mix in items:
                rec["used_in"] = sorted(set(rec["used_in"]) | set(items[mix]["used_in"]))

    for rec in items.values():                                   # related / part_of ids must exist
        for r in rec["related"] + rec["part_of"]:
            if r not in items:
                problems.append(f"{rec['id']}.md: related id '{r}' has no ingredient file")

    OUT.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    reviewed = sum(i["reviewed"] for i in items.values())
    to_check = [i["id"] for i in items.values() if i.get("check")]
    print(f"{len(items)} ingredients -> {OUT}  ({reviewed} reviewed)")
    missing = sorted(ing_ids - set(items))
    print(f"{len(missing)} ingredient classes without a file: {', '.join(missing)}")
    unused = sorted(i for i, r in items.items() if not r["used_in"])
    print(f"{len(unused)} not used in any recipe: {', '.join(unused)}")
    print(f"{len(to_check)} marked 'check:' (name/identity to verify): {', '.join(to_check)}")
    if problems:
        print("\nProblems:")
        for p in problems:
            print("  -", p)
        sys.exit(1)


if __name__ == "__main__":
    main()
