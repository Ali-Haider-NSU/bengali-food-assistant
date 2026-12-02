"""Router + session: one user message in, one reply out.

    text -> canonicalizer (Gemini) -> resolver (dish / ingredient) -> session (follow-ups,
    clarifications) -> answer engine / photo lookup -> Reply

Session memory makes follow-ups work:
    "খিচুড়ির রেসিপি দাও"  ->  "৮ জনের জন্য হলে?"   (dish remembered)
    "shutki"               ->  "কোনটা বোঝাচ্ছেন? ১. শুঁটকি ভুনা ২. শুঁটকি ভর্তা"  ->  "২"
"""
import re
from dataclasses import dataclass, field
from types import SimpleNamespace

from food_assistant.answer import AnswerEngine
from food_assistant.answer import knowledge as kb
from food_assistant.input_layer.resolver import Resolver
from .photos import local_photos

DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
YES = {"হ্যাঁ", "হ্যা", "হুম", "জি", "জ্বি", "ঠিক", "hya", "ha", "haa", "yes", "ji", "jii", "hum"}
NEED_DISH = {"get_recipe", "ingredients", "scale_servings", "substitute", "show_video", "cooking_help"}


@dataclass
class Session:
    dish_id: str | None = None
    ingredient_id: str | None = None
    servings: int | None = None
    pending: dict | None = None          # waiting for the user to pick one of several matches
    history: list = field(default_factory=list)


@dataclass
class Reply:
    text: str
    kind: str
    images: list = field(default_factory=list)      # local paths (later also web results)
    options: list = field(default_factory=list)     # [{id, name_bn}] for clarification buttons
    debug: dict = field(default_factory=dict)


def _default_canonicalize(text):
    from food_assistant.input_layer.canonicalize import canonicalize
    return canonicalize(text)


class Router:
    def __init__(self, canonicalize=None, resolver=None, engine=None, photos=local_photos):
        self.canonicalize = canonicalize or _default_canonicalize
        self.resolver = resolver or Resolver()
        self.engine = engine or AnswerEngine()
        self.photos = photos

    # ------------------------------------------------------------ main entry
    def handle(self, text: str, s: Session) -> Reply:
        text = text.strip()
        if s.pending:
            choice = self._read_choice(text, s.pending)
            pending, s.pending = s.pending, None
            if choice:
                q = pending["query"]
                return self._finish(text, q, s, dish_id=choice, ing_id=pending.get("ingredient_id"),
                                    debug={"chosen": choice})
            # not a choice: treat as a new message

        q, model = self.canonicalize(text)
        dish, ing = self._resolve(text, q)
        debug = {"model": model, "intent": q.intent, "standard_bn": q.standard_bn,
                 "dish_match": (dish.id, dish.score, dish.zone), "ing_match": (ing.id, ing.score, ing.zone)}

        if dish.zone == "ask" and q.intent != "ingredient_info":
            options = self._options(dish)
            if len(options) > 1 or (options and options[0]["id"] != s.dish_id):
                s.pending = {"query": q, "options": options,
                             "ingredient_id": ing.id if ing.zone == "accept" else None}
                lines = ["কোনটা বোঝাচ্ছেন?"] + [f"{kb.bn_int(k)}. {o['name_bn']}" for k, o in enumerate(options, 1)]
                return self._log(text, s, Reply("\n".join(lines), "clarify", options=options, debug=debug))

        dish_id = dish.id if dish.zone == "accept" else None
        ing_id = ing.id if ing.zone == "accept" else None
        return self._finish(text, q, s, dish_id, ing_id, debug)

    # ------------------------------------------------------------ steps
    def _resolve(self, text, q):
        """Try the user's own words first, then the standard Bengali rewrite."""
        out = []
        for task in ("dish", "ingredient"):
            m = self.resolver.resolve(text, tasks={task})
            if m.zone != "accept" and q.standard_bn:
                m2 = self.resolver.resolve(q.standard_bn, tasks={task})
                if (m2.zone, m2.score) > (m.zone, m.score) or m2.zone == "accept":
                    m = m2
            out.append(m)
        dish, ing = out
        # canonicalizer's romanised dish guess, if it is exactly one of our ids
        if dish.zone != "accept" and getattr(q, "dish", None) in kb.dishes():
            dish = SimpleNamespace(id=q.dish, score=100.0, zone="accept", candidates=[])
        return dish, ing

    def _finish(self, text, q, s: Session, dish_id, ing_id, debug) -> Reply:
        intent = q.intent

        # follow-up: no dish in this message -> keep talking about the last one
        if not dish_id and s.dish_id and (intent in NEED_DISH or q.servings) and not (ing_id and intent == "ingredient_info"):
            dish_id = s.dish_id
            debug["from_session"] = True
        if q.servings and intent in {"other", "cooking_help", "ingredients"} and dish_id and not ing_id:
            intent = "scale_servings" if intent == "other" else intent

        # servings belong to a dish: new dish without a number -> back to the recipe default
        if dish_id != s.dish_id:
            s.servings = None
        if q.servings:
            s.servings = q.servings
        servings = s.servings

        ans = self.engine.answer(intent, dish_id, ing_id, servings, question=q.standard_bn or text)
        s.dish_id = ans.dish_id or dish_id or s.dish_id
        s.ingredient_id = ans.ingredient_id or ing_id

        if ans.kind == "photo":
            return self._log(text, s, self._photo_reply(dish_id, ing_id, debug))
        if ans.kind == "identify":
            return self._log(text, s, Reply("ছবি পাঠান, আমি চেনার চেষ্টা করব।", "identify", debug=debug))
        debug.update(used_llm=ans.used_llm, sources=ans.sources)
        return self._log(text, s, Reply(ans.text, ans.kind, debug=debug))

    def _photo_reply(self, dish_id, ing_id, debug) -> Reply:
        if dish_id:
            item, task, name = dish_id, "dish", kb.get_dish(dish_id)["name_bn"]
        elif ing_id:
            item, task = ing_id, "ingredient"
            name = (kb.get_ingredient(ing_id) or {}).get("name_bn", ing_id)
        else:
            return Reply("কোন খাবারের ছবি দেখতে চান?", "ask_dish", debug=debug)
        images = self.photos(item, task)
        if not images:
            return Reply(f"{name}-এর ছবি এখনো যোগ করা হয়নি। চাইলে রেসিপিটা দেখাতে পারি।", "photo", debug=debug)
        return Reply(f"{name}-এর ছবি:", "photo", images=images, debug=debug)

    # ------------------------------------------------------------ clarification
    def _options(self, m) -> list[dict]:
        ids = [cid for task, cid, score in m.candidates if task == "dish" and score >= 60]
        ids = ids or [m.id]
        return [{"id": cid, "name_bn": kb.get_dish(cid)["name_bn"]} for cid in dict.fromkeys(ids)][:3]

    def _read_choice(self, text: str, pending: dict) -> str | None:
        options = pending["options"]
        t = text.translate(DIGITS).strip().lower().rstrip(".।")
        if re.fullmatch(r"\d", t) and 1 <= int(t) <= len(options):
            return options[int(t) - 1]["id"]
        if t in YES and len(options) == 1:
            return options[0]["id"]
        m = self.resolver.resolve(text, tasks={"dish"})
        ids = [o["id"] for o in options]
        return m.id if m.id in ids and m.zone in {"accept", "ask"} else None

    def _log(self, text, s: Session, reply: Reply) -> Reply:
        s.history.append({"user": text, "kind": reply.kind, "dish_id": s.dish_id})
        return reply
