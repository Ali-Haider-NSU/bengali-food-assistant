"""perceive(): photo -> which dish or ingredient it shows.

Two interchangeable perceivers, same output:
    perceiver(path) -> {"task": "dish"|"ingredient"|"ood"|"none", "id": str|None, "confidence": str,
                        "prob": float, "candidates": [{"task", "id", "prob"}, ...]}
- SiglipPerceiver: our own model (frozen SigLIP + linear heads from notebook B1), local, no API.
- GeminiPerceiver: Gemini vision forced to answer with one of our ids (fallback, needs the API).
Later the fine-tuned Qwen3-VL becomes a third one with the same interface.
"""
import json
import mimetypes
import os
from pathlib import Path
from typing import Optional

import numpy as np
from pydantic import BaseModel

from food_assistant.answer import knowledge as kb


class PerceiveResult(BaseModel):
    task: str                    # "dish" | "ingredient" | "none"
    id: Optional[str] = None     # one of the ids in the list, or null
    confidence: str = "low"      # "high" | "medium" | "low"


def _catalogue() -> str:
    dishes = "\n".join(f"- {i}: {d['name_bn']} ({d['name_en']})" for i, d in kb.dishes().items())
    ings = "\n".join(f"- {i}: {d['name_bn']} ({d['name_en']})" for i, d in kb.ingredients().items())
    return f"DISHES:\n{dishes}\n\nINGREDIENTS (spices, raw and powdered):\n{ings}"


PROMPT = """Look at the photo and decide which ONE item from the lists below it shows.
Return task="dish" with a dish id, task="ingredient" with an ingredient id, or task="none" with id=null
if the photo is not food from these lists (or is not food at all).
Use only ids that appear in the lists. confidence: "high" if clearly that item, "medium" if likely,
"low" if unsure between several items.

{catalogue}"""


class GeminiPerceiver:
    def __call__(self, path: str) -> dict:
        from google.genai import types
        from food_assistant.gemini import generate, extract_text

        mime = mimetypes.guess_type(path)[0] or "image/jpeg"
        image = types.Part.from_bytes(data=Path(path).read_bytes(), mime_type=mime)
        config = types.GenerateContentConfig(response_mime_type="application/json",
                                             response_schema=PerceiveResult, temperature=0)
        response, model = generate([image, PROMPT.format(catalogue=_catalogue())], config=config)
        parsed = getattr(response, "parsed", None)
        data = parsed.model_dump() if isinstance(parsed, BaseModel) else json.loads(extract_text(response))
        ok = (data.get("task") == "dish" and data.get("id") in kb.dishes()) or \
             (data.get("task") == "ingredient" and data.get("id") in kb.ingredients())
        if not ok:
            data = {"task": "none", "id": None, "confidence": "low"}
        data["model"] = model
        return data


# ---------------------------------------------------------------- own model: SigLIP + linear heads (B1)
MODELS = Path(__file__).resolve().parents[1] / "models" / "siglip"


def _softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class SiglipPerceiver:
    """Frozen SigLIP image encoder + the logistic-regression heads trained in notebook B1.

    models/siglip/siglip_heads.json          {"model_id": ...}
    models/siglip/siglip_head_router.npz     dish vs ingredient
    models/siglip/siglip_head_dish.npz       84 dishes + 6 OOD
    models/siglip/siglip_head_ingredient.npz 55 ingredients
    Runs on CPU (about 1-3 s per photo); the encoder is loaded on the first photo.
    """

    def __init__(self, model_dir: Path = MODELS, top_k: int = 3):
        meta = json.loads((Path(model_dir) / "siglip_heads.json").read_text(encoding="utf-8"))
        self.model_id = meta["model_id"]
        self.heads = {}
        for name in ("router", "dish", "ingredient"):
            z = np.load(Path(model_dir) / f"siglip_head_{name}.npz")
            self.heads[name] = (z["W"].astype(np.float32), z["b"].astype(np.float32), [str(c) for c in z["classes"]])
        self.ood = set(meta.get("ood", []))
        self.top_k = top_k
        self._encoder = None

    def _load(self):
        import torch
        from transformers import AutoImageProcessor, SiglipVisionModel
        self._torch = torch
        self._proc = AutoImageProcessor.from_pretrained(self.model_id)
        self._encoder = SiglipVisionModel.from_pretrained(self.model_id).eval()

    def embed(self, path: str) -> np.ndarray:
        from PIL import Image, ImageOps
        if self._encoder is None:
            self._load()
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        x = self._proc(images=[img], return_tensors="pt")["pixel_values"]
        with self._torch.inference_mode():
            f = self._encoder(pixel_values=x).pooler_output[0].float().numpy()
        return f / (np.linalg.norm(f) + 1e-8)

    def classify(self, e: np.ndarray) -> dict:
        W, b, classes = self.heads["router"]
        z = float(W[0] @ e + b[0])                   # binary head: positive class is classes[1]
        p1 = 1 / (1 + np.exp(-z))
        head = classes[1] if p1 >= 0.5 else classes[0]
        W, b, classes = self.heads[head]
        probs = _softmax(W @ e + b)
        order = np.argsort(-probs)[: self.top_k]
        cands = [{"task": "ood" if classes[i] in self.ood else head, "id": classes[i], "prob": round(float(probs[i]), 3)}
                 for i in order]
        top = cands[0]
        conf = "high" if top["prob"] >= 0.6 else "medium" if top["prob"] >= 0.35 else "low"
        return {"task": top["task"], "id": top["id"], "prob": top["prob"], "confidence": conf,
                "candidates": cands, "head": head, "head_prob": round(float(max(p1, 1 - p1)), 3),
                "model": f"{self.model_id.split('/')[-1]} + linear heads"}

    def __call__(self, path: str) -> dict:
        return self.classify(self.embed(path))


def make_perceiver():
    """PERCEIVER=siglip|gemini; default: SigLIP when its exported heads are in models/siglip/."""
    choice = os.environ.get("PERCEIVER", "").lower()
    if choice == "gemini" or (choice != "siglip" and not (MODELS / "siglip_heads.json").exists()):
        return GeminiPerceiver()
    return SiglipPerceiver()
