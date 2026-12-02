"""Answer engine: one structured request in, one Bengali answer out.

Structured intents (recipe, ingredients, servings, substitutes, ingredient info) are answered
straight from the knowledge base. Open questions ("কতক্ষণ ভাজব?", "তেল বেশি হয়ে গেছে, কী করব?")
go to a language model that only sees the matching recipe / ingredient entry (RAG).

The model is pluggable: anything with  __call__(system: str, prompt: str) -> str.
GeminiEngine is the default now; the fine-tuned VLM replaces it later.
"""
from dataclasses import dataclass, field

from . import knowledge as kb

INTENTS_NEED_DISH = {"get_recipe", "ingredients", "scale_servings", "substitute", "show_video"}

SYSTEM_PROMPT = """You are a Bengali home-cooking assistant for Bangladeshi food.
Rules:
- Reply ONLY in standard written Bengali (চলিত ভাষা), with Bengali digits. Never English, never Banglish.
- Use the KNOWLEDGE section as your source of facts (quantities, times, steps). Do not invent quantities.
- If the KNOWLEDGE does not answer the question, say so in one short sentence, then you may give
  general cooking advice, clearly starting that part with "সাধারণ পরামর্শ:".
- Be short and practical: 2-6 sentences or a short list. No greetings, no repeating the question.
- Food safety: if something sounds unsafe (spoiled food, raw meat, allergies), say so plainly."""


@dataclass
class Answer:
    text: str                                   # Markdown, Bengali
    kind: str                                   # recipe | ingredients | substitutes | ingredient_info
    #                                             | video | llm | ask_dish | photo | identify | unknown
    dish_id: str | None = None
    ingredient_id: str | None = None
    servings: int | None = None
    used_llm: bool = False
    sources: list = field(default_factory=list)  # knowledge entries the answer is based on


class GeminiEngine:
    """Default model: Gemini text model through the shared client (retries + fallbacks)."""

    def __init__(self, temperature: float = 0.3):
        self.temperature = temperature

    def __call__(self, system: str, prompt: str) -> str:
        from google.genai import types
        from food_assistant.gemini import generate, extract_text
        config = types.GenerateContentConfig(system_instruction=system, temperature=self.temperature)
        response, _model = generate(prompt, config=config)
        return extract_text(response).strip()


class AnswerEngine:
    def __init__(self, llm=None):
        self.llm = llm or GeminiEngine()

    # ------------------------------------------------------------ main entry
    def answer(self, intent: str, dish_id: str | None = None, ingredient_id: str | None = None,
               servings: int | None = None, question: str = "") -> Answer:
        dish = kb.get_dish(dish_id) if dish_id else None
        ing = kb.get_ingredient(ingredient_id) if ingredient_id else None

        if intent == "ingredient_info" or (ing and not dish and intent in {"other", "cooking_help", "identify"}):
            if ing:
                if question and intent != "ingredient_info":
                    return self._ask_llm(question, None, ing, None)
                return Answer(kb.format_ingredient_info(ing), "ingredient_info",
                              ingredient_id=ingredient_id, sources=[f"ingredient:{ingredient_id}"])
            return Answer("কোন উপকরণের কথা জানতে চাইছেন? নামটা আরেকবার বলুন।", "unknown")

        if intent in {"show_image", "identify"}:
            return Answer("", "photo" if intent == "show_image" else "identify",
                          dish_id=dish_id, ingredient_id=ingredient_id)

        if intent in INTENTS_NEED_DISH and not dish:
            return Answer("কোন খাবারের কথা বলছেন? খাবারের নামটা বলুন।", "ask_dish")

        if intent == "get_recipe":
            return Answer(kb.format_recipe(dish, servings), "recipe", dish_id, servings=servings,
                          sources=[f"dish:{dish_id}"])
        if intent in {"ingredients", "scale_servings"}:
            if intent == "scale_servings" and not servings:
                return Answer("কতজনের জন্য রান্না করবেন? সংখ্যাটা বলুন।", "ask_servings", dish_id)
            return Answer(kb.format_ingredients(dish, servings), "ingredients", dish_id, servings=servings,
                          sources=[f"dish:{dish_id}"])
        if intent == "substitute":
            if ing or question:                 # a specific ingredient: let the model answer from both entries
                return self._ask_llm(question or f"{ing['name_bn']}-এর বদলে কী দেওয়া যায়?", dish, ing, servings)
            return Answer(kb.format_substitutes(dish), "substitutes", dish_id, sources=[f"dish:{dish_id}"])
        if intent == "show_video":
            url = dish.get("youtube")
            text = f"{dish['name_bn']} রান্নার ভিডিও: {url}" if url else \
                f"{dish['name_bn']}-এর ভিডিও লিংক এখনো যোগ করা হয়নি। চাইলে রেসিপিটা দেখাতে পারি।"
            return Answer(text, "video", dish_id)

        # cooking_help / other: open question, answered from the recipe if we know the dish
        if dish or ing:
            return self._ask_llm(question, dish, ing, servings)
        if question:
            return self._ask_llm(question, None, None, None)
        return Answer("বুঝতে পারিনি। কোন খাবার বা উপকরণ নিয়ে জানতে চান?", "unknown")

    # ------------------------------------------------------------ model path (RAG)
    def _ask_llm(self, question: str, dish: dict | None, ing: dict | None, servings: int | None) -> Answer:
        parts, sources = [], []
        if dish:
            parts.append(kb.recipe_context(dish, servings))
            sources.append(f"dish:{dish['id']}")
        if ing:
            parts.append(kb.format_ingredient_info(ing))
            sources.append(f"ingredient:{ing['id']}")
        knowledge = "\n\n---\n\n".join(parts) if parts else "(কোনো মিল পাওয়া রেসিপি নেই)"
        prompt = f"KNOWLEDGE:\n{knowledge}\n\nQUESTION:\n{question}"
        text = self.llm(SYSTEM_PROMPT, prompt)
        return Answer(text, "llm", dish["id"] if dish else None, ing["id"] if ing else None,
                      servings, used_llm=True, sources=sources)
