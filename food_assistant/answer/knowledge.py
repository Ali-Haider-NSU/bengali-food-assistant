"""Knowledge base access: load dishes/ingredients, scale quantities, format Bengali answers.

Everything here is deterministic (no model): numbers come from arithmetic on qty_min/qty_max,
text comes from the .md files the user wrote and reviewed.
"""
import json
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data" / "knowledge"

BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
FRACTION_GLYPHS = {0.25: "¼", 0.5: "½", 0.75: "¾", 1 / 3: "⅓", 2 / 3: "⅔"}

COUNT_UNITS = {"টি", "টুকরা", "কোয়া", "আঁটি"}            # whole things: round to whole numbers
SMALL_UNITS = {"গ্রাম", "মিলি", "মিলিলিটার"}                # round to 5 / 10


# ---------------------------------------------------------------- loading
@lru_cache(maxsize=1)
def dishes() -> dict:
    return json.loads((DATA / "dishes.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def ingredients() -> dict:
    path = DATA / "ingredients.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def get_dish(dish_id: str) -> dict | None:
    return dishes().get(dish_id)


def get_ingredient(ing_id: str) -> dict | None:
    return ingredients().get(ing_id)


# ---------------------------------------------------------------- numbers
def bn_int(n: int) -> str:
    return str(n).translate(BN_DIGITS)


def bn_number(x: float) -> str:
    """2.5 -> '২½', 0.25 -> '¼', 3 -> '৩', 1.33 -> '১⅓'."""
    whole = int(x)
    frac = x - whole
    for value, glyph in FRACTION_GLYPHS.items():
        if abs(frac - value) < 0.02:
            return (bn_int(whole) if whole else "") + glyph
    if frac < 0.02:
        return bn_int(whole)
    return f"{x:.1f}".rstrip("0").rstrip(".").translate(BN_DIGITS)


def round_qty(x: float, unit: str) -> float:
    """Round a scaled quantity to something a cook can measure."""
    if unit in COUNT_UNITS:
        return max(1, round(x))
    if unit in SMALL_UNITS:
        step = 10 if x >= 100 else 5
        return max(step, round(x / step) * step)
    if x < 3:                                   # spoons, cups, kg, litres: quarters when small
        return max(0.25, round(x * 4) / 4)
    return round(x * 2) / 2                     # halves when larger


def scale_ingredient(ing: dict, factor: float) -> dict:
    """Return a copy with 'amount' rewritten for the new servings (text-only amounts kept)."""
    out = dict(ing)
    lo, hi = ing.get("qty_min"), ing.get("qty_max")
    if lo is None or factor == 1:
        return out
    lo, hi = round_qty(lo * factor, ing["unit"]), round_qty((hi or lo) * factor, ing["unit"])
    out["qty_min"], out["qty_max"] = lo, hi
    out["amount"] = bn_number(lo) if lo == hi else f"{bn_number(lo)}–{bn_number(hi)}"
    return out


def scaled_ingredients(dish: dict, servings: int | None) -> tuple[list[dict], float]:
    base = dish.get("servings") or 4
    factor = (servings / base) if servings else 1.0
    return [scale_ingredient(i, factor) for i in dish["ingredients"]], factor


# ---------------------------------------------------------------- formatting (Markdown, Bengali)
def _ing_line(i: dict) -> str:
    qty = " ".join(p for p in (i["amount"], i["unit"]) if p)
    line = f"- {i['name']}" + (f" — {qty}" if qty else "")
    return line + (f" ({i['note']})" if i.get("note") else "")


SCALE_TIP = "লবণ, মরিচ ও মসলা পরিমাণ বাড়ালে সরাসরি গুণ করবেন না; একটু কম দিয়ে শুরু করে স্বাদ দেখে বাড়ান।"


def format_ingredients(dish: dict, servings: int | None = None) -> str:
    ings, factor = scaled_ingredients(dish, servings)
    n = servings or dish.get("servings") or 4
    lines = [f"**{dish['name_bn']} — {bn_int(n)} জনের জন্য উপকরণ**", ""]
    lines += [_ing_line(i) for i in ings]
    if factor >= 1.5:
        lines += ["", f"💡 {SCALE_TIP}"]
    return "\n".join(lines)


def format_recipe(dish: dict, servings: int | None = None) -> str:
    n = servings or dish.get("servings") or 4
    meta = [f"{bn_int(n)} জন"]
    if dish.get("prep_time_min") is not None and dish.get("cook_time_min") is not None:
        meta.append(f"প্রস্তুতি {bn_int(dish['prep_time_min'])} মিনিট, রান্না {bn_int(dish['cook_time_min'])} মিনিট")
    if dish.get("difficulty"):
        meta.append(dish["difficulty"])
    ings, factor = scaled_ingredients(dish, servings)

    out = [f"## {dish['name_bn']}", " · ".join(meta), "", dish.get("intro", ""), "", "### উপকরণ"]
    out += [_ing_line(i) for i in ings]
    out += ["", "### প্রণালী"]
    out += [f"{bn_int(k)}. {s}" for k, s in enumerate(dish["steps"], 1)]
    for title, key in (("টিপস", "tips"), ("বিকল্প", "substitutes"), ("সাধারণ ভুল", "common_mistakes")):
        if dish.get(key):
            out += ["", f"### {title}"] + [f"- {x}" for x in dish[key]]
    if factor >= 1.5:
        out += ["", f"💡 {SCALE_TIP}"]
    return "\n".join(out).strip()


def format_substitutes(dish: dict) -> str:
    if not dish.get("substitutes"):
        return f"{dish['name_bn']}-এর জন্য কোনো বিকল্প উপকরণের তথ্য আমার কাছে নেই।"
    return "\n".join([f"**{dish['name_bn']} — বিকল্প উপকরণ**", ""] + [f"- {x}" for x in dish["substitutes"]])


def format_ingredient_info(ing: dict) -> str:
    out = [f"## {ing['name_bn']}"]
    if ing.get("category"):
        out.append(" · ".join(x for x in (ing.get("category"), ing.get("form")) if x))
    for title, key in (("দেখতে কেমন", "description"), ("স্বাদ", "taste")):
        if ing.get(key):
            out += ["", f"**{title}:** {ing[key]}"]
    for title, key in (("রান্নায় ব্যবহার", "uses"), ("বিকল্প", "substitutes")):
        if ing.get(key):
            out += ["", f"### {title}"] + [f"- {x}" for x in ing[key]]
    for title, key in (("পরিমাণ", "how_much"), ("সংরক্ষণ", "storage"), ("কেনার টিপস", "buying_tips")):
        if ing.get(key):
            out += ["", f"**{title}:** {ing[key]}"]
    used = [dishes()[d]["name_bn"] for d in ing.get("used_in", []) if d in dishes()]
    if used:
        shown = ", ".join(used[:8])
        more = f" এবং আরো {bn_int(len(used) - 8)}টি" if len(used) > 8 else ""
        out += ["", f"**যেসব রান্নায় লাগে:** {shown}{more}"]
    return "\n".join(out)


def recipe_context(dish: dict, servings: int | None = None) -> str:
    """Plain recipe text given to the language model as its only source of facts."""
    return format_recipe(dish, servings)
