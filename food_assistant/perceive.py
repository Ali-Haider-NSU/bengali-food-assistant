"""perceive(): photo -> which dish or ingredient it shows.

Now: Gemini vision, forced to answer with one of OUR ids (JSON schema), so the result always maps
to a knowledge-base entry. Later: the fine-tuned Qwen3-VL replaces this class with the same
interface:  perceiver(path) -> {"task": "dish"|"ingredient"|"none", "id": str|None, "confidence": str}
"""
import json
import mimetypes
from pathlib import Path
from typing import Optional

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
