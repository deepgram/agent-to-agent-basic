"""Synthetic customers. Same seed, same personas."""
from __future__ import annotations

import random

from cafe.contract import Persona
from cafe.sim._fixture_menu import default_menu

BUDGET_CAP = {"low": 6.0, "medium": 12.0, "high": 20.0}   # most a persona will spend on their intent, dollars
BUDGETS = (["low", "medium", "high"], [0.3, 0.45, 0.25])
MOODS = (["neutral", "rushed", "chatty", "grumpy"], [0.4, 0.2, 0.2, 0.2])
TONES = ["warm", "efficient", "playful", "calm"]
TONE_WEIGHTS = [0.4, 0.2, 0.25, 0.15]   # skewed on purpose: a cafe's crowd has a character, so a best profile exists
PATIENCE = {"rushed": (5, 9), "default": (6, 14)}          # lines before walking out; contract range is 4..14
MAX_INTENT = 3


def _intent(rng: random.Random, menu: dict[str, dict], budget: str) -> list[str]:
    """1 to MAX_INTENT non-add-on items whose total fits the budget."""
    keys = sorted(k for k, v in menu.items() if v.get("category") != "addon")
    if not keys:
        raise ValueError("menu has no drinks or food")
    picks = rng.sample(keys, min(rng.randint(1, MAX_INTENT), len(keys)))
    cap = BUDGET_CAP[budget]
    while len(picks) > 1 and sum(menu[k]["price"] for k in picks) > cap:
        picks.remove(max(picks, key=lambda k: (menu[k]["price"], k)))
    if menu[picks[0]]["price"] > cap:
        picks = [min(keys, key=lambda k: (menu[k]["price"], k))]
    return picks


def make_personas(n: int, seed: int, menu: dict[str, dict] | None = None) -> list[Persona]:
    """`n` personas sampled from `random.Random(seed)`. `menu` defaults to cafe/menu.json or the fixture menu."""
    rng = random.Random(seed)
    menu = menu if menu is not None else default_menu()
    personas = []
    for i in range(n):
        budget = rng.choices(*BUDGETS)[0]
        mood = rng.choices(*MOODS)[0]
        tone = rng.choices(TONES, TONE_WEIGHTS)[0]
        lo, hi = PATIENCE["rushed" if mood == "rushed" else "default"]
        personas.append(Persona(
            id=i,
            budget=budget,
            patience=rng.randint(lo, hi),
            mood=mood,
            tone_pref=tone,
            upsell_openness=round(rng.random(), 2),
            intent=_intent(rng, menu, budget),
        ))
    return personas
