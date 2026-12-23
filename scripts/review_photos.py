"""Photo review page: click the bad photos, download the list, then apply it.

    python -m scripts.review_photos --dataset new_dishes          # writes data/review_new_dishes.html
    explorer.exe "$(wslpath -w data/review_new_dishes.html)"
    # click wrong dish / poster / text / logo / collage photos -> "Download list"
    python -m scripts.review_photos --apply /mnt/c/Users/Asus/Downloads/rejected_new_dishes.txt
    python -m scripts.prepare_images --threshold 3 --max-side 512 --min-side 128 --quality 90

--apply moves the RAW source files to data/rejected_raw/<dataset>/<class>/ (outside data/raw), so the
next prepare_images run leaves them out. Nothing is deleted; move a file back to undo.
"""
import argparse
import csv
import html
import shutil
from collections import defaultdict
from pathlib import Path

DATA = Path("data")
REJECTED = DATA / "rejected_raw"

PAGE = """<!doctype html><meta charset="utf-8"><title>Review {dataset}</title>
<style>
body{{font-family:system-ui,sans-serif;margin:0 0 70px;background:#111;color:#ddd}}
h2{{margin:18px 12px 6px;font-size:17px}} h2 small{{color:#888;font-weight:normal}}
.grid{{display:flex;flex-wrap:wrap;gap:4px;padding:0 12px}}
.grid img{{width:150px;height:150px;object-fit:cover;cursor:pointer;border:3px solid transparent;border-radius:4px}}
.grid img.bad{{border-color:#e33;opacity:.35}}
#bar{{position:fixed;bottom:0;left:0;right:0;background:#222;padding:10px 14px;display:flex;gap:14px;align-items:center}}
button{{font-size:15px;padding:6px 14px;cursor:pointer}} nav a{{color:#8bf;margin-right:8px;font-size:13px}}
</style>
<p style="margin:12px">Click every photo that is <b>not</b> clearly this dish: another dish, a poster or
thumbnail with big text/logo, a collage, raw ingredients only, a person in front. Click again to undo.
Hover shows the source file name. Your clicks are saved in this browser, so you can close and come back.</p>
<nav style="margin:0 12px">{nav}</nav>
{sections}
<div id="bar"><b id="n">0</b> marked <button onclick="dl()">Download list</button>
<button onclick="if(confirm('Clear all marks?')){{bad.clear();sync()}}">Clear</button></div>
<script>
const KEY="review_{dataset}";
let bad=new Set(JSON.parse(localStorage.getItem(KEY)||"[]"));
function sync(){{document.querySelectorAll(".grid img").forEach(i=>i.classList.toggle("bad",bad.has(i.dataset.src)));
 document.getElementById("n").textContent=bad.size;localStorage.setItem(KEY,JSON.stringify([...bad]))}}
document.querySelectorAll(".grid img").forEach(i=>i.onclick=()=>{{bad.has(i.dataset.src)?bad.delete(i.dataset.src):bad.add(i.dataset.src);sync()}});
function dl(){{const a=document.createElement("a");
 a.href=URL.createObjectURL(new Blob([[...bad].join("\\n")+"\\n"],{{type:"text/plain"}}));
 a.download="rejected_{dataset}.txt";a.click()}}
sync();
</script>"""


def build(dataset: str) -> Path:
    by_class = defaultdict(list)
    with open(DATA / "inventory.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["dataset"] == dataset and r["status"] == "ok" and r["out_path"]:
                by_class[r["source_class"]].append(r)
    if not by_class:
        raise SystemExit(f"no clean photos for dataset '{dataset}' in data/inventory.csv")
    out = DATA / f"review_{dataset}.html"
    nav, sections = [], []
    for cls in sorted(by_class):
        rows = by_class[cls]
        nav.append(f'<a href="#{html.escape(cls)}">{html.escape(cls)} ({len(rows)})</a>')
        imgs = "".join(
            f'<img loading="lazy" src="{html.escape(Path(r["out_path"]).relative_to(DATA).as_posix())}" '
            f'data-src="{html.escape(r["src_path"])}" title="{html.escape(Path(r["src_path"]).name)}">'
            for r in rows)
        sections.append(f'<h2 id="{html.escape(cls)}">{html.escape(cls)} <small>{len(rows)} photos</small></h2>'
                        f'<div class="grid">{imgs}</div>')
    out.write_text(PAGE.format(dataset=dataset, nav="".join(nav), sections="".join(sections)), encoding="utf-8")
    print(f"{sum(map(len, by_class.values()))} photos in {len(by_class)} classes -> {out}")
    return out


def apply(list_file: Path):
    paths = [Path(p.strip()) for p in list_file.read_text(encoding="utf-8").splitlines() if p.strip()]
    moved, missing = 0, 0
    for src in paths:
        if not src.exists():
            missing += 1
            continue
        rel = src.relative_to(DATA / "raw")                 # <dataset>/<class>/<file>
        dest = REJECTED / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))
        moved += 1
    print(f"moved {moved} raw photos to {REJECTED}/ ({missing} already gone)")
    print("now re-run: python -m scripts.prepare_images --threshold 3 --max-side 512 --min-side 128 --quality 90")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="new_dishes")
    ap.add_argument("--apply", type=Path, help="rejected_<dataset>.txt downloaded from the review page")
    a = ap.parse_args()
    apply(a.apply) if a.apply else build(a.dataset)
