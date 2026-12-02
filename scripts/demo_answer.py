"""Try the answer engine.

Structured (no API call except for open questions):
    python -m scripts.demo_answer --dish alu_bhorta
    python -m scripts.demo_answer --dish khichuri --intent scale_servings --servings 8
    python -m scripts.demo_answer --ingredient bay_leaf --intent ingredient_info
    python -m scripts.demo_answer --dish alu_bhorta --intent cooking_help --ask "আলু কতক্ষণ সেদ্ধ করব?"

Free text (Gemini canonicalizer -> resolver -> answer engine), like the chat will do:
    python -m scripts.demo_answer --text "alu bhorta 8 joner jonno ki ki lagbe"
"""
import argparse

from food_assistant.answer import AnswerEngine
from food_assistant.input_layer.resolver import Resolver


def from_text(text: str, engine: AnswerEngine):
    from food_assistant.input_layer.canonicalize import canonicalize
    q, model = canonicalize(text)
    print(f"[canonical via {model}] intent={q.intent} dish={q.dish} ingredient={q.ingredient} "
          f"servings={q.servings}\n  {q.standard_bn}")
    r = Resolver()
    dish = r.resolve(text, tasks={"dish"})
    if dish.zone != "accept":
        dish = r.resolve(q.standard_bn, tasks={"dish"})
    ing = r.resolve(text, tasks={"ingredient"})
    if ing.zone != "accept":
        ing = r.resolve(q.standard_bn, tasks={"ingredient"})
    dish_id = dish.id if dish.zone == "accept" else None
    ing_id = ing.id if ing.zone == "accept" else None
    print(f"[resolver] dish={dish_id} ({dish.score})  ingredient={ing_id} ({ing.score})\n")
    return engine.answer(q.intent, dish_id, ing_id, q.servings, question=q.standard_bn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text")
    ap.add_argument("--dish")
    ap.add_argument("--ingredient")
    ap.add_argument("--intent", default="get_recipe")
    ap.add_argument("--servings", type=int)
    ap.add_argument("--ask", default="")
    a = ap.parse_args()

    engine = AnswerEngine()
    ans = from_text(a.text, engine) if a.text else \
        engine.answer(a.intent, a.dish, a.ingredient, a.servings, question=a.ask)
    print(ans.text)
    print(f"\n[kind={ans.kind} llm={ans.used_llm} sources={ans.sources}]")


if __name__ == "__main__":
    main()
