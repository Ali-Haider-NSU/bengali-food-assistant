"""Recognise photos with the local SigLIP model (no chat, no API).

    python -m scripts.try_perceive data/images/dishes/khichuri/khichuri_0001.jpg [more photos...]
The first call downloads / loads the encoder (once), later photos take about 1-3 s each on CPU.
"""
import sys
import time

from food_assistant.perceive import SiglipPerceiver

p = SiglipPerceiver()
for path in sys.argv[1:]:
    t = time.time()
    r = p(path)
    cands = ", ".join(f"{c['id']} {c['prob']:.2f}" for c in r["candidates"])
    print(f"{path}\n  -> {r['task']}/{r['id']} ({r['confidence']})  [{cands}]  {time.time() - t:.1f}s")
