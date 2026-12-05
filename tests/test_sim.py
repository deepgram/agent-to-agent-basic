"""Task B tests: personas, the hidden rule, and rule-mode orders. No LLM, no network.

Stubs (until Task A lands): `load_menu` below is a fixed test menu, and `EMOTION_DIALS` stands in for
`cafe.dials.EMOTIONS`. Nothing here imports Task A's modules.
"""
from __future__ import annotations

import asyncio
import random
from dataclasses import asdict

import pytest

from cafe.contract import LineItem, OrderResult, Persona, Profile, Utterance
from cafe.sim import (cafe_system_prompt, hidden_best_profile, make_personas, profile_distance,
                      simulate_order)
from cafe.sim import hidden_rule

SIGNAL_GAP = 1.0        # hidden-best mean rating must beat the bad profile by at least this
N_SIGNAL = 200

EMOTION_DIALS = sorted(hidden_rule.EMOTIONS)   # stub for cafe.dials.EMOTIONS


def load_menu() -> dict[str, dict]:
    """Stub for cafe.menu.load_menu: a fixed menu so the tests don't depend on Task A's menu.json."""
    return {
        "drip_coffee": {"price": 2.75, "cost": 0.35, "category": "drink"},
        "latte": {"price": 4.75, "cost": 1.20, "category": "drink"},
        "cold_brew": {"price": 4.25, "cost": 0.80, "category": "drink"},
        "croissant": {"price": 3.50, "cost": 1.80, "category": "food"},
        "muffin": {"price": 3.25, "cost": 1.50, "category": "food"},
        "sandwich": {"price": 8.50, "cost": 5.50, "category": "food"},
        "extra_shot": {"price": 0.90, "cost": 0.15, "category": "addon"},
        "vanilla_syrup": {"price": 0.75, "cost": 0.08, "category": "addon"},
        "oat_milk": {"price": 0.80, "cost": 0.25, "category": "addon"},
        "cookie": {"price": 2.00, "cost": 0.60, "category": "addon"},
    }


MENU = load_menu()
BAD = Profile(version=0, emotion_weights={"angry": 0.9}, pace=1.4, upsell_level=1.0)
PLAIN = Profile(version=1, emotion_weights={"confident": 0.6, "joyful": 0.6}, pace=1.0, upsell_level=0.5)


def run(coro):
    return asyncio.run(coro)


async def _orders(profile: Profile, personas: list[Persona], seed: int) -> list[OrderResult]:
    rng = random.Random(seed)
    return [await simulate_order(profile, p, MENU, rng) for p in personas]


def _mean_rating(orders: list[OrderResult]) -> float:
    """Walkouts count as 1 star, so driving customers away can't raise the mean."""
    return sum(o.rating if o.completed else 1 for o in orders) / len(orders)


# ---- personas ----------------------------------------------------------------------------------------------


def test_same_seed_same_personas():
    assert [asdict(p) for p in make_personas(50, 7, MENU)] == [asdict(p) for p in make_personas(50, 7, MENU)]


def test_different_seed_different_personas():
    assert [asdict(p) for p in make_personas(50, 7, MENU)] != [asdict(p) for p in make_personas(50, 8, MENU)]


def test_personas_within_contract_ranges():
    from cafe.sim.personas import BUDGET_CAP
    for p in make_personas(300, 3, MENU):
        assert p.budget in ("low", "medium", "high")
        assert p.mood in ("rushed", "neutral", "chatty", "grumpy")
        assert p.tone_pref in ("warm", "efficient", "playful", "calm")
        assert 4 <= p.patience <= 14
        assert 0 <= p.upsell_openness <= 1
        assert 1 <= len(p.intent) <= 3 and len(set(p.intent)) == len(p.intent)
        assert all(MENU[k]["category"] != "addon" for k in p.intent)
        assert sum(MENU[k]["price"] for k in p.intent) <= BUDGET_CAP[p.budget]


def test_personas_default_menu_without_argument():
    personas = make_personas(5, 1)
    assert len(personas) == 5 and all(p.intent for p in personas)


# ---- orders --------------------------------------------------------------------------------------------------


def _assert_valid(o: OrderResult, persona: Persona, profile: Profile):
    assert isinstance(o, OrderResult)
    assert o.persona_id == persona.id
    assert o.turns == len(o.utterances) >= 2
    assert all(isinstance(u, Utterance) and u.speaker in ("cafe", "customer") and u.text for u in o.utterances)
    assert o.utterances[0].speaker == "cafe"
    for u in o.utterances:
        if u.speaker == "customer":
            assert u.dials == {}
        else:
            assert set(u.dials) <= set(profile.emotion_weights) | set(profile.base_dials)
            assert set(EMOTION_DIALS) & set(u.dials) or not profile.emotion_weights
    if o.completed:
        assert o.rating in (1, 2, 3, 4, 5)
        assert o.items and all(isinstance(i, LineItem) and i.qty >= 1 for i in o.items)
        assert [i.item for i in o.items if not i.was_upsell] == persona.intent
        assert all(MENU[i.item]["category"] == "addon" for i in o.items if i.was_upsell)
        assert all(i.price == MENU[i.item]["price"] and i.cost == MENU[i.item]["cost"] for i in o.items)
        assert "[DONE]" in o.utterances[-1].text
    else:
        assert o.rating is None and o.items == []
        assert "[LEAVE]" in o.utterances[-1].text
    assert o.review_text and "\n" not in o.review_text


@pytest.mark.parametrize("profile", [PLAIN, BAD], ids=["plain", "bad"])
def test_simulate_order_always_valid(profile):
    personas = make_personas(120, 11, MENU)
    for p, o in zip(personas, run(_orders(profile, personas, 5))):
        _assert_valid(o, p, profile)


def test_simulate_order_deterministic():
    personas = make_personas(40, 2, MENU)
    a = run(_orders(PLAIN, personas, 99))
    b = run(_orders(PLAIN, personas, 99))
    assert [asdict(o) for o in a] == [asdict(o) for o in b]


def test_cafe_lines_use_profile_gains_and_base_dials():
    profile = Profile(version=1, base_dials={"accent_ireland": 0.5},
                      emotion_weights={"serene": 0.6, "sad": 0.0}, pace=1.0, upsell_level=1.0)
    personas = make_personas(20, 4, MENU)
    for o in run(_orders(profile, personas, 1)):
        for u in o.utterances:
            if u.speaker == "cafe":
                assert u.dials == {"accent_ireland": 0.5, "serene": 0.6}


def test_upsell_is_flagged_and_happens():
    always = Profile(version=1, emotion_weights={"affectionate": 0.6}, pace=1.0, upsell_level=0.6)
    personas = make_personas(200, 6, MENU)
    orders = run(_orders(always, personas, 6))
    upsells = [i for o in orders for i in o.items if i.was_upsell]
    assert upsells and all(i.qty == 1 for i in upsells)
    never = run(_orders(Profile(version=1, emotion_weights={"affectionate": 0.6}, upsell_level=0.0), personas, 6))
    assert not any(i.was_upsell for o in never for i in o.items)


def test_signal_hidden_best_beats_bad_profile():
    """The most important test: without this gap the review agent has nothing to learn."""
    personas = make_personas(N_SIGNAL, 1, MENU)
    best = hidden_best_profile(personas)
    good = _mean_rating(run(_orders(best, personas, 1)))
    bad = _mean_rating(run(_orders(BAD, personas, 1)))
    assert good - bad >= SIGNAL_GAP, (good, bad)


def test_signal_hidden_best_beats_a_plain_profile():
    personas = make_personas(N_SIGNAL, 2, MENU)
    best = hidden_best_profile(personas)
    assert _mean_rating(run(_orders(best, personas, 2))) > _mean_rating(run(_orders(PLAIN, personas, 2)))


def test_rushed_persona_walks_out_of_long_slow_conversation():
    rushed = Persona(id=1, budget="high", patience=4, mood="rushed", tone_pref="efficient",
                     upsell_openness=0.9, intent=["latte", "croissant", "muffin"])
    slow = Profile(version=1, emotion_weights={"serene": 0.8}, pace=0.7, upsell_level=1.0)
    for seed in range(10):
        o = run(simulate_order(slow, rushed, MENU, random.Random(seed)))
        assert o.completed is False and o.rating is None


# ---- hidden rule ---------------------------------------------------------------------------------------------


def test_line_reaction_prefers_ideal():
    warm = Persona(id=0, budget="medium", patience=10, mood="neutral", tone_pref="warm",
                   upsell_openness=0.5, intent=["latte"])
    ideal = hidden_rule.line_reaction(warm, {"affectionate": 0.6}, 0.95)
    off = hidden_rule.line_reaction(warm, {"confident": 0.7}, 0.95)
    angry = hidden_rule.line_reaction(warm, {"angry": 0.9}, 1.4)
    assert -1 <= angry < off < ideal <= 1
    assert hidden_rule.line_reaction(warm, {"accent_ireland": 1.0}, 0.95) == 0.0


def test_grumpy_dislikes_playful():
    p = Persona(id=0, budget="medium", patience=10, mood="grumpy", tone_pref="playful",
                upsell_openness=0.5, intent=["latte"])
    q = Persona(**{**asdict(p), "mood": "neutral"})
    assert hidden_rule.line_reaction(p, {"playful_animated": 0.7}, 1.05) < \
        hidden_rule.line_reaction(q, {"playful_animated": 0.7}, 1.05)


def test_pushy_upsell_lowers_acceptance():
    p = Persona(id=0, budget="high", patience=10, mood="neutral", tone_pref="efficient",
                upsell_openness=0.8, intent=["latte"])
    assert hidden_rule.upsell_probability(p, 0.3) > hidden_rule.upsell_probability(p, 0.9)
    assert hidden_rule.pushiness_penalty(p, 0.3) == 0 < hidden_rule.pushiness_penalty(p, 0.9)
    rng = random.Random(0)
    assert sum(hidden_rule.accepts_upsell(p, 0.3, rng) for _ in range(500)) > \
        sum(hidden_rule.accepts_upsell(p, 1.0, rng) for _ in range(500))


def test_hidden_best_profile_shape():
    personas = make_personas(N_SIGNAL, 1, MENU)
    best = hidden_best_profile(personas)
    assert best == hidden_best_profile(personas)
    live = {e: g for e, g in best.emotion_weights.items() if g > 0}
    assert 1 <= len(live) <= 5 and all(e in hidden_rule.EMOTIONS and 0 < g <= 1 for e, g in live.items())
    assert 0.7 <= best.pace <= 1.4 and 0 <= best.upsell_level <= 1
    for v in [*best.emotion_weights.values(), best.pace, best.upsell_level]:
        assert round(v, 2) == v


def test_hidden_best_follows_the_crowd():
    def crowd(tone):
        return [Persona(id=i, budget="medium", patience=10, mood="neutral", tone_pref=tone,
                        upsell_openness=0.5, intent=["latte"]) for i in range(20)]
    calm, efficient = hidden_best_profile(crowd("calm")), hidden_best_profile(crowd("efficient"))
    assert calm.emotion_weights == {"serene": 0.6} and calm.pace == 0.85 and calm.upsell_level == 0.4
    assert efficient.emotion_weights == {"confident": 0.7} and efficient.pace == 1.15


def test_profile_distance():
    a = Profile(version=1, emotion_weights={"serene": 0.6}, pace=0.9, upsell_level=0.4)
    b = Profile(version=2, voice="flux-luke-en", base_dials={"accent_wales": 1.0},
                emotion_weights={"confident": 0.3}, pace=1.1, upsell_level=0.4)
    assert profile_distance(a, a) == 0
    assert profile_distance(a, b) == pytest.approx(profile_distance(b, a))
    assert profile_distance(a, b) == pytest.approx((0.6 ** 2 + 0.3 ** 2 + 0.2 ** 2) ** 0.5)
    same_but_voice = Profile(version=9, voice="flux-luke-en", base_dials={"accent_wales": 1.0},
                             emotion_weights={"serene": 0.6}, pace=0.9, upsell_level=0.4)
    assert profile_distance(a, same_but_voice) == 0


# ---- prompt --------------------------------------------------------------------------------------------------


def test_cafe_system_prompt():
    profile = Profile(version=1, emotion_weights={"sympathetic": 0.6, "affectionate": 0.55, "angry": 0.0},
                      pace=1.0, upsell_level=0.5)
    prompt = cafe_system_prompt(profile, MENU)
    assert "$4.75" in prompt and "latte" in prompt and "cookie" in prompt
    assert "[sympathetic 0.6]" in prompt and "[affectionate 0.55]" in prompt
    assert "angry" not in prompt
    assert "50%" in prompt
    assert "Never suggest add-ons" in cafe_system_prompt(Profile(version=1, upsell_level=0.0), MENU)
