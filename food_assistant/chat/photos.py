"""Photo lookup (first version, local files only).

Order: your curated reference photos  ->  dataset photos.
    data/reference/<id>/*.jpg        (put 4-5 photos per text-only dish here)
    data/images/dishes/<id>/*.jpg    (dataset, 43 dishes)
    data/images/ingredients/<id>/*.jpg
A web fallback comes in A3; until then a dish without photos returns [].
"""
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in EXTS) if folder.is_dir() else []


def local_photos(item_id: str, task: str = "dish", k: int = 3) -> list[str]:
    folders = [DATA / "reference" / item_id, DATA / "images" / ("dishes" if task == "dish" else "ingredients") / item_id]
    for folder in folders:
        files = _files(folder)
        if files:
            step = max(1, len(files) // k)          # spread picks over the folder, not the first k near-duplicates
            return [str(p) for p in files[::step][:k]]
    return []
