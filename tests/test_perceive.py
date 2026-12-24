"""SiglipPerceiver head maths with tiny fake heads (no model download, no torch)."""
import json

import numpy as np
import pytest
from food_assistant.perceive import SiglipPerceiver


@pytest.fixture
def perceiver(tmp_path):
    d = 4
    eye = np.eye(d, dtype=np.float32)
    json.dump({"model_id": "fake/siglip", "ood": ["pizza"]}, open(tmp_path / "siglip_heads.json", "w"))
    # router: feature 3 high -> ingredient
    np.savez(tmp_path / "siglip_head_router.npz", W=eye[3:4] * 10, b=np.array([-5], np.float32),
             classes=np.array(["dish", "ingredient"]))
    np.savez(tmp_path / "siglip_head_dish.npz", W=eye[:3] * 10, b=np.zeros(3, np.float32),
             classes=np.array(["alu_bhorta", "khichuri", "pizza"]))
    np.savez(tmp_path / "siglip_head_ingredient.npz", W=eye[1:4] * 10, b=np.zeros(3, np.float32),
             classes=np.array(["cumin", "ajwain", "bay_leaf"]))
    return SiglipPerceiver(tmp_path)


def test_dish_high_confidence(perceiver):
    r = perceiver.classify(np.array([1, 0, 0, 0], np.float32))
    assert (r["task"], r["id"], r["confidence"]) == ("dish", "alu_bhorta", "high")
    assert len(r["candidates"]) == 3 and r["candidates"][0]["prob"] > 0.9


def test_router_sends_to_ingredient_head(perceiver):
    r = perceiver.classify(np.array([0, 0, 0, 1], np.float32))
    assert r["head"] == "ingredient" and r["id"] == "bay_leaf" and r["task"] == "ingredient"


def test_ood_label(perceiver):
    r = perceiver.classify(np.array([0, 0, 1, 0], np.float32))
    assert r["task"] == "ood" and r["id"] == "pizza"


def test_unsure_is_low_confidence(perceiver):
    r = perceiver.classify(np.array([0.05, 0.05, 0.05, 0], np.float32))
    assert r["confidence"] == "low" and r["prob"] < 0.5
