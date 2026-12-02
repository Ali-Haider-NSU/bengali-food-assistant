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
