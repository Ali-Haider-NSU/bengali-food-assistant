"""Router + session tests. The canonicalizer and the language model are fakes; resolver and
knowledge base are real."""
from types import SimpleNamespace

import pytest
from food_assistant.answer import AnswerEngine
from food_assistant.chat import Router, Session


def Q(intent, standard_bn="", dish=None, ingredient=None, servings=None):
    return SimpleNamespace(intent=intent, standard_bn=standard_bn, dish=dish,
                           ingredient=ingredient, servings=servings, reply_lang="bn")


# what the Gemini canonicalizer would return for each test message
CANON = {
    "khichuri recipe dao": Q("get_recipe", "খিচুড়ির রেসিপি দাও"),
    "৮ জনের জন্য হলে?": Q("scale_servings", "৮ জনের জন্য হলে?", servings=8),
    "কতক্ষণ রান্না করব?": Q("cooking_help", "কতক্ষণ রান্না করব?"),
    "shutki": Q("get_recipe", "শুঁটকি"),
    "polao": Q("get_recipe", "পোলাও"),
    "luchi recipe": Q("get_recipe", "লুচির রেসিপি"),
    "তেজপাতা দেখতে কেমন": Q("ingredient_info", "তেজপাতা দেখতে কেমন", ingredient="bay leaf"),
    "alu bhorta chobi dekhao": Q("show_image", "আলু ভর্তার ছবি দেখাও"),
    "luchi chobi dekhao": Q("show_image", "লুচির ছবি দেখাও"),
    "ভাত গলে গেলে কী করব": Q("other", "ভাত গলে গেলে কী করব"),
    "porota kivabe banay": Q("get_recipe", "পরোটা কিভাবে বানায়", dish="porota"),
    "nonsense": Q("other", "আজ আবহাওয়া কেমন"),
}


class FakeLLM:
    def __init__(self):
        self.calls = []

    def __call__(self, system, prompt):
        self.calls.append(prompt)
        return "নকল উত্তর"


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def router(llm):
    return Router(canonicalize=lambda t: (CANON.get(t) or Q("other", t), "fake"),
                  engine=AnswerEngine(llm=llm),
                  photos=lambda item, task: [f"{item}_1.jpg"] if item == "alu_bhorta" else [])


def test_recipe_then_servings_follow_up(router):
    s = Session()
    r = router.handle("khichuri recipe dao", s)
    assert r.kind == "recipe" and s.dish_id == "khichuri"
    r = router.handle("৮ জনের জন্য হলে?", s)
    assert r.kind == "ingredients" and "৮ জনের জন্য উপকরণ" in r.text and r.debug.get("from_session")


def test_open_follow_up_uses_remembered_dish(router, llm):
    s = Session()
    router.handle("khichuri recipe dao", s)
    r = router.handle("কতক্ষণ রান্না করব?", s)
    assert r.kind == "llm" and "খিচুড়ি" in llm.calls[-1]


def test_new_dish_resets_servings(router):
    s = Session()
    router.handle("khichuri recipe dao", s)
    router.handle("৮ জনের জন্য হলে?", s)
    r = router.handle("luchi recipe", s)
    assert s.servings is None and "৪ জন" in r.text


@pytest.mark.parametrize("answer, expected", [("২", "shutki_bhorta"), ("2", "shutki_bhorta"), ("ভর্তা", None)])
def test_clarify_then_choose(router, answer, expected):
    s = Session()
    r = router.handle("shutki", s)
    assert r.kind == "clarify" and len(r.options) >= 2 and s.pending
    ids = [o["id"] for o in r.options]
    r = router.handle(answer, s)
    if expected:
        assert expected in ids
        assert s.dish_id == ids[1] and r.kind == "recipe"


def test_clarify_by_name(router):
    s = Session()
    r = router.handle("polao", s)
    assert r.kind == "clarify"
    r = router.handle("sada polao", s)
    assert s.dish_id == "sada_polao" and r.kind == "recipe" and s.pending is None


def test_clarify_dropped_on_new_question(router):
    s = Session()
    router.handle("shutki", s)
    r = router.handle("khichuri recipe dao", s)
    assert s.dish_id == "khichuri" and s.pending is None and r.kind == "recipe"


def test_ingredient_info(router):
    s = Session()
    r = router.handle("তেজপাতা দেখতে কেমন", s)
    assert r.kind == "ingredient_info" and "তেজপাতা" in r.text


def test_photo_found(router):
    r = router.handle("alu bhorta chobi dekhao", Session())
    assert r.kind == "photo" and r.images == ["alu_bhorta_1.jpg"]


def test_photo_missing_for_text_only_dish(router):
    r = router.handle("luchi chobi dekhao", Session())
    assert r.kind == "photo" and not r.images and "এখনো যোগ করা হয়নি" in r.text


def test_general_question_goes_to_llm(router, llm):
    r = router.handle("ভাত গলে গেলে কী করব", Session())
    assert r.kind == "llm"


def test_canonicalizer_dish_guess_used(router):
    s = Session()
    router.handle("porota kivabe banay", s)
    assert s.dish_id == "porota"


def test_history_kept(router):
    s = Session()
    router.handle("khichuri recipe dao", s)
    router.handle("৮ জনের জন্য হলে?", s)
    assert [h["kind"] for h in s.history] == ["recipe", "ingredients"]


# ---------------------------------------------------------------- buttons and uploaded photos
def test_quick_button_uses_current_dish(router):
    s = Session()
    router.handle("khichuri recipe dao", s)
    r = router.handle_intent("ingredients", s, "উপকরণ")
    assert r.kind == "ingredients" and "খিচুড়ি" in r.text


def test_quick_button_without_dish_asks(router):
    assert router.handle_intent("get_recipe", Session()).kind == "ask_dish"


def _photo_router(llm, result):
    return Router(canonicalize=lambda t: (CANON.get(t) or Q("other", t), "fake"),
                  engine=AnswerEngine(llm=llm), photos=lambda i, t: [], perceive=lambda path: result)


def test_photo_identifies_dish_and_sets_session(llm):
    r = _photo_router(llm, {"task": "dish", "id": "alu_bhorta", "confidence": "high"})
    s = Session()
    rep = r.handle_image("x.jpg", "", s)
    assert rep.kind == "identify" and "আলু ভর্তা" in rep.text and s.dish_id == "alu_bhorta"
    assert r.handle_intent("get_recipe", s).kind == "recipe"          # follow-up on the photo's dish


def test_photo_with_question(llm):
    r = _photo_router(llm, {"task": "dish", "id": "khichuri", "confidence": "medium"})
    rep = r.handle_image("x.jpg", "কতক্ষণ রান্না করব?", Session())
    assert rep.text.startswith("নিশ্চিত নই") and "খিচুড়ি" in llm.calls[-1]


def test_photo_ingredient(llm):
    r = _photo_router(llm, {"task": "ingredient", "id": "bay_leaf", "confidence": "high"})
    rep = r.handle_image("x.jpg", "", Session())
    assert "তেজপাতা" in rep.text and "দেখতে কেমন" in rep.text


def test_photo_not_recognised(llm):
    r = _photo_router(llm, {"task": "none", "id": None, "confidence": "low"})
    assert "চিনতে পারিনি" in r.handle_image("x.jpg", "", Session()).text


# ---------------------------------------------------------------- photo button follow-ups (bug from first UI test)
def test_photo_button_uses_current_dish(router):
    s = Session()
    router.handle("alu bhorta chobi dekhao", s)                   # sets the dish
    s2 = Session(dish_id="alu_bhorta", focus="dish")
    r = router.handle_intent("show_image", s2, "ছবি")
    assert r.kind == "photo" and r.images == ["alu_bhorta_1.jpg"]


def test_photo_button_after_ingredient_shows_ingredient(router):
    s = Session()
    router.handle("khichuri recipe dao", s)
    router.handle("তেজপাতা দেখতে কেমন", s)
    calls = []
    router.photos = lambda item, task: calls.append((item, task)) or []
    router.handle_intent("show_image", s, "ছবি")
    assert calls == [("bay_leaf", "ingredient")]


def test_photo_button_without_dish_then_name(router):
    s = Session()
    r = router.handle_intent("show_image", s, "ছবি")
    assert r.kind == "ask_dish" and s.awaiting == "show_image"
    r = router.handle("alu bhorta", s)                           # bare name answers the question
    assert r.kind == "photo" and r.images == ["alu_bhorta_1.jpg"]


def test_bare_dish_name_shows_recipe(router):
    r = router.handle("luchi", Session())
    assert r.kind == "recipe"


# ---------------------------------------------------------------- own-model perceiver: candidates, ood
def test_photo_unsure_asks_then_choice(llm):
    p = {"task": "dish", "id": "rui_kalia", "prob": 0.38, "confidence": "medium",
         "candidates": [{"task": "dish", "id": "rui_kalia", "prob": 0.38},
                        {"task": "dish", "id": "gorur_kalia", "prob": 0.31},
                        {"task": "dish", "id": "kala_bhuna", "prob": 0.12}]}
    r = _photo_router(llm, p)
    s = Session()
    rep = r.handle_image("x.jpg", "", s)
    assert rep.kind == "clarify" and [o["id"] for o in rep.options] == ["rui_kalia", "gorur_kalia", "kala_bhuna"]
    assert "৩৮%" in rep.text
    rep = r.handle("২", s)
    assert rep.kind == "identify" and s.dish_id == "gorur_kalia" and "গরুর" in rep.text


def test_photo_confident_no_question(llm):
    p = {"task": "dish", "id": "khichuri", "prob": 0.91, "confidence": "high",
         "candidates": [{"task": "dish", "id": "khichuri", "prob": 0.91},
                        {"task": "dish", "id": "labra", "prob": 0.04}]}
    rep = _photo_router(llm, p).handle_image("x.jpg", "", Session())
    assert rep.kind == "identify" and rep.text.startswith("এটা **")


def test_photo_ood(llm):
    p = {"task": "ood", "id": "pizza", "prob": 0.95, "confidence": "high",
         "candidates": [{"task": "ood", "id": "pizza", "prob": 0.95}]}
    rep = _photo_router(llm, p).handle_image("x.jpg", "", Session())
    assert "বাংলা খাবার নয়" in rep.text


def test_photo_unsure_ingredients_choice_by_name(llm):
    p = {"task": "ingredient", "id": "ajwain", "prob": 0.4, "confidence": "medium",
         "candidates": [{"task": "ingredient", "id": "ajwain", "prob": 0.4},
                        {"task": "ingredient", "id": "radhuni", "prob": 0.35}]}
    r = _photo_router(llm, p)
    s = Session()
    assert r.handle_image("x.jpg", "", s).kind == "clarify"
    rep = r.handle("radhuni", s)
    assert s.ingredient_id == "radhuni" and "রাঁধুনি" in rep.text
