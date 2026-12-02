"""Answer engine tests. No network: the language model is replaced by a fake that records its input."""
import pytest
from food_assistant.answer import AnswerEngine
from food_assistant.answer import knowledge as kb


class FakeLLM:
    def __init__(self):
        self.calls = []

    def __call__(self, system, prompt):
        self.calls.append((system, prompt))
        return "নকল উত্তর"


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def eng(llm):
    return AnswerEngine(llm=llm)


# ---------------------------------------------------------------- numbers
@pytest.mark.parametrize("x, s", [(3, "৩"), (0.5, "½"), (2.5, "২½"), (0.25, "¼"), (1.75, "১¾"), (12, "১২")])
def test_bn_number(x, s):
    assert kb.bn_number(x) == s


@pytest.mark.parametrize("x, unit, out", [
    (2.6, "টি", 3), (0.4, "টি", 1),            # whole things, at least one
    (233, "গ্রাম", 230), (12, "গ্রাম", 10),       # grams in 10s / 5s
    (0.6, "চা চামচ", 0.5), (4.3, "কাপ", 4.5),    # quarters small, halves large
])
def test_round_qty(x, unit, out):
    assert kb.round_qty(x, unit) == out


# ---------------------------------------------------------------- scaling
def _ing(dish_id, name_part, servings):
    ings, _ = kb.scaled_ingredients(kb.get_dish(dish_id), servings)
    return next(i for i in ings if name_part in i["name"])


def test_scale_double():
    assert _ing("alu_bhorta", "আলু", 8)["amount"] == "৮"


def test_scale_half():
    assert _ing("alu_bhorta", "আলু", 2)["amount"] == "২"


def test_scale_range_kept():
    i = _ing("begun_bhorta", "কাঁচা মরিচ", 8)           # "২–৩" for 4 -> "৪–৬" for 8
    assert i["amount"] == "৪–৬"


def test_text_amount_untouched():
    i = _ing("alu_bhorta", "লবণ", 10)
    assert i["qty_min"] is None and i["amount"] == ""


# ---------------------------------------------------------------- structured intents (no model)
def test_recipe(eng, llm):
    a = eng.answer("get_recipe", "alu_bhorta")
    assert a.kind == "recipe" and "### প্রণালী" in a.text and "১." in a.text
    assert not a.used_llm and not llm.calls


def test_recipe_scaled_has_tip(eng):
    a = eng.answer("get_recipe", "alu_bhorta", servings=8)
    assert "৮ জন" in a.text and "স্বাদ দেখে বাড়ান" in a.text


def test_scale_servings(eng):
    a = eng.answer("scale_servings", "khichuri", servings=8)
    assert a.kind == "ingredients" and "৮ জনের জন্য উপকরণ" in a.text


def test_scale_without_number_asks(eng):
    assert eng.answer("scale_servings", "khichuri").kind == "ask_servings"


def test_substitutes_list(eng):
    a = eng.answer("substitute", "alu_bhorta")
    assert a.kind == "substitutes" and "সরিষার তেল" in a.text


def test_ingredient_info(eng, llm):
    a = eng.answer("ingredient_info", ingredient_id="bay_leaf")
    assert a.kind == "ingredient_info" and "তেজপাতা" in a.text and "যেসব রান্নায় লাগে" in a.text
    assert not llm.calls


def test_text_only_dish_works(eng):
    a = eng.answer("get_recipe", "luchi")
    assert a.kind == "recipe" and "লুচি" in a.text


def test_missing_dish_asks(eng):
    assert eng.answer("get_recipe").kind == "ask_dish"


def test_video_missing_link(eng):
    assert "এখনো যোগ করা হয়নি" in eng.answer("show_video", "alu_bhorta").text


def test_photo_intent_passed_on(eng):
    a = eng.answer("show_image", "alu_bhorta")
    assert a.kind == "photo" and a.dish_id == "alu_bhorta"


# ---------------------------------------------------------------- model path (RAG)
def test_cooking_help_uses_recipe_as_context(eng, llm):
    a = eng.answer("cooking_help", "alu_bhorta", question="আলু কতক্ষণ সেদ্ধ করব?")
    assert a.used_llm and a.kind == "llm" and a.sources == ["dish:alu_bhorta"]
    system, prompt = llm.calls[0]
    assert "আলু ভর্তা" in prompt and "আলু কতক্ষণ সেদ্ধ করব?" in prompt
    assert "Bengali" in system


def test_specific_substitute_gets_both_entries(eng, llm):
    eng.answer("substitute", "biriyani", ingredient_id="saffron", question="জাফরান না থাকলে কী দেব?")
    prompt = llm.calls[0][1]
    assert "বিরিয়ানি" in prompt and "জাফরান" in prompt


def test_general_question_without_dish(eng, llm):
    a = eng.answer("other", question="ভাত গলে গেলে কী করব?")
    assert a.used_llm and "(কোনো মিল পাওয়া রেসিপি নেই)" in llm.calls[0][1]
