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
NEED_DISH = {"get_recipe", "ingredients", "scale_servings", "substitute", "show_video", "cooking_help", "show_image"}
SHORT_WORDS = 3          # "khichuri", "alu bhorta", "শুঁটকি ভর্তা দাও": a bare name, not a question


@dataclass
class Session:
    dish_id: str | None = None
    ingredient_id: str | None = None
    servings: int | None = None
    pending: dict | None = None          # waiting for the user to pick one of several matches
    awaiting: str | None = None          # intent we asked a dish for ("কোন খাবারের ছবি?")
    focus: str | None = None             # "dish" | "ingredient": what the last answer was about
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
    def __init__(self, canonicalize=None, resolver=None, engine=None, photos=local_photos, perceive=None):
        self.canonicalize = canonicalize or _default_canonicalize
        self.resolver = resolver or Resolver()
        self.engine = engine or AnswerEngine()
        self.photos = photos
        self._perceive = perceive                    # photo -> {task, id, confidence}; Gemini by default

    @property
    def perceive(self):
        if self._perceive is None:
            from food_assistant.perceive import make_perceiver
            self._perceive = make_perceiver()
        return self._perceive

    # ------------------------------------------------------------ buttons (no canonicalizer call)
    def handle_intent(self, intent: str, s: Session, label: str = "") -> Reply:
        """Quick-action buttons: recipe / ingredients / substitutes / photo for the current dish."""
        s.pending = None
        q = SimpleNamespace(intent=intent, standard_bn="", dish=None, ingredient=None, servings=None)
        return self._finish(label or intent, q, s, None, None, {"button": intent})

    # ------------------------------------------------------------ uploaded photo
    ASK_BELOW = 0.45          # top guess under this (and a real runner-up): ask the user to pick

    def handle_image(self, path: str, text: str, s: Session) -> Reply:
        s.pending = None
        p = self.perceive(path)
        debug = {"perceive": p}
        task, item = p.get("task"), p.get("id")

        if task == "ood":                                  # pizza, burger...: recognised, but not our cuisine
            name = self.resolver.info("ood", item).get("name_bn", item)
            return self._log(text or "[ছবি]", s, Reply(
                f"এটা দেখতে **{name}**-এর মতো, যা বাংলা খাবার নয়। আমি বাংলা রান্না ও মসলা নিয়ে সাহায্য করতে পারি; "
                "বাংলা কোনো খাবারের ছবি দিন বা নাম লিখুন।", "identify", debug=debug))

        cands = [c for c in p.get("candidates", []) if self._known(c["task"], c["id"])]
        if cands and p.get("prob", 1.0) < self.ASK_BELOW and len(cands) > 1 and cands[1]["prob"] >= 0.10:
            options = [{"id": c["id"], "task": c["task"], "name_bn": self._name(c["task"], c["id"])} for c in cands[:3]]
            s.pending = {"photo": True, "options": options, "text": text, "debug": debug}
            lines = ["ছবিটা নিশ্চিতভাবে চিনতে পারছি না। কোনটা?"] + [
                f"{kb.bn_int(k)}. {o['name_bn']} ({kb.bn_int(round(c['prob'] * 100))}%)"
                for k, (o, c) in enumerate(zip(options, cands), 1)]
            return self._log(text or "[ছবি]", s, Reply("\n".join(lines), "clarify", options=options, debug=debug))

        if not self._known(task, item):
            return self._log(text or "[ছবি]", s, Reply(
                "ছবিতে আমার জানা কোনো বাংলা খাবার বা মসলা চিনতে পারিনি। আরেকটা পরিষ্কার ছবি পাঠাতে পারেন, "
                "অথবা খাবারের নাম লিখে দিন।", "identify", debug=debug))
        return self._identified(task, item, p.get("confidence") == "high", text, s, debug)

    def _known(self, task, item) -> bool:
        return bool((task == "dish" and kb.get_dish(item)) or (task == "ingredient" and kb.get_ingredient(item)))

    def _name(self, task, item) -> str:
        return (kb.get_dish(item) if task == "dish" else kb.get_ingredient(item))["name_bn"]

    def _identified(self, task, item, sure: bool, text: str, s: Session, debug: dict) -> Reply:
        if task == "dish":
            s.dish_id, s.ingredient_id, s.servings, s.focus = item, None, None, "dish"
        else:
            s.ingredient_id, s.focus = item, "ingredient"
        name = self._name(task, item)
        head = f"{'এটা' if sure else 'নিশ্চিত নই, তবে সম্ভবত এটা'} **{name}**।"
        if text:                                    # photo + question: answer about the recognised item
            r = self.handle(text, s)
            r.text = f"{head}\n\n{r.text}"
            r.debug.update(debug)
            return r
        if task == "dish":
            body = kb.get_dish(item).get("intro", "")
            tail = "রেসিপি, উপকরণ বা কতজনের জন্য রান্না করবেন জানালে সেভাবে বলে দেব।"
            return self._log("[ছবি]", s, Reply(f"{head}\n\n{body}\n\n{tail}", "identify", debug=debug))
        info = kb.format_ingredient_info(kb.get_ingredient(item))
        return self._log("[ছবি]", s, Reply(f"{head}\n\n{info}", "identify", debug=debug))

    # ------------------------------------------------------------ main entry
    def handle(self, text: str, s: Session) -> Reply:
        text = text.strip()
        if s.pending:
            choice = self._read_choice(text, s.pending)
            pending, s.pending = s.pending, None
            if choice and pending.get("photo"):
                task = next(o["task"] for o in pending["options"] if o["id"] == choice)
                debug = {**pending.get("debug", {}), "chosen": choice}
                return self._identified(task, choice, True, pending.get("text", ""), s, debug)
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
        bare_name = len(text.split()) <= SHORT_WORDS and intent in {"other", "get_recipe", "identify"}

        # we asked "which dish?" last turn and got a bare name: finish that request
        awaiting, s.awaiting = s.awaiting, None
        if awaiting and (dish_id or ing_id) and bare_name:
            intent = awaiting
            debug["answers_question"] = awaiting
        elif bare_name and intent == "other" and dish_id:
            intent = "get_recipe"                 # just a dish name: show its recipe

        # photo of the thing we were just talking about (dish or ingredient)
        if intent == "show_image" and not dish_id and not ing_id:
            if s.focus == "ingredient" and s.ingredient_id:
                ing_id = s.ingredient_id
            elif s.dish_id:
                dish_id = s.dish_id
            debug["from_session"] = bool(dish_id or ing_id)

        # follow-up: no dish in this message -> keep talking about the last one
        if not dish_id and s.dish_id and intent != "show_image" and (intent in NEED_DISH or q.servings) \
                and not (ing_id and intent == "ingredient_info"):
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
        s.ingredient_id = ans.ingredient_id or ing_id or s.ingredient_id
        if ans.kind in {"ask_dish", "ask_servings"}:
            s.awaiting = intent
        if dish_id or ing_id:
            s.focus = "dish" if dish_id else "ingredient"

        if ans.kind == "photo":
            reply = self._photo_reply(dish_id, ing_id, debug)
            if reply.kind == "ask_dish":
                s.awaiting = "show_image"
            return self._log(text, s, reply)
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
        m = self.resolver.resolve(text, tasks={o.get("task", "dish") for o in options})
        ids = [o["id"] for o in options]
        return m.id if m.id in ids and m.zone in {"accept", "ask"} else None

    def _log(self, text, s: Session, reply: Reply) -> Reply:
        s.history.append({"user": text, "kind": reply.kind, "dish_id": s.dish_id})
        return reply
