"""One order, start to finish: cafe line -> mood update from the hidden rule -> customer line -> ...

Text only: this never calls TTS or the steering service. Run one order by hand:

    python -m cafe.sim --mode rule --seed 1 --profile best
    python -m cafe.sim --mode llm --seed 1               (needs an LLM key in .env)
"""
from __future__ import annotations

import argparse
import asyncio
import os
import random
from pathlib import Path

from cafe.contract import LineItem, Mode, OrderResult, Persona, Profile, Utterance
from cafe.sim import hidden_rule
from cafe.sim._fixture_menu import addons, default_menu, display_name
from cafe.sim.cafe_agent import RuleCafe
from cafe.sim.customer import RuleCustomer, ending

START_MOOD = {"neutral": 0.35, "chatty": 0.5, "rushed": 0.25, "grumpy": 0.15}   # mood runs -1..+1
LINE_WEIGHT = 0.4           # mood change per cafe line = LINE_WEIGHT * line_reaction
WALKOUT_MOOD = -0.6         # below this, the customer leaves at their next line
RATING_NOISE = 0.3          # std dev of the rating noise, in stars
MAX_LLM_LINES = 16          # safety cap on an llm-mode conversation

REVIEWS = {
    1: "Awful. The barista's manner put me right off.",
    2: "Got my order, but the service grated on me.",
    3: "Fine. Nothing special either way.",
    4: "Nice service, felt looked after.",
    5: "Loved it! Exactly the kind of service I like.",
}
WALKOUT_REVIEW = "Walked out before finishing my order."


class _Session:
    """Tracks the transcript and the customer's hidden mood."""

    def __init__(self, profile: Profile, persona: Persona):
        self.profile, self.persona = profile, persona
        self.mood = START_MOOD.get(persona.mood, START_MOOD["neutral"])
        self.utterances: list[Utterance] = []

    def add(self, utt: Utterance) -> None:
        self.utterances.append(utt)
        delta = -hidden_rule.turn_penalty(self.persona, len(self.utterances))
        if utt.speaker == "cafe":
            delta += LINE_WEIGHT * hidden_rule.line_reaction(self.persona, utt.dials, self.profile.pace)
        self.nudge(delta)

    def nudge(self, delta: float) -> None:
        self.mood = max(-1.0, min(1.0, self.mood + delta))

    def must_leave(self) -> bool:
        """Checked before each customer line: too unhappy, or their next line would exceed their patience."""
        return self.mood < WALKOUT_MOOD or len(self.utterances) >= self.persona.patience


def _line_items(menu: dict[str, dict], intent: list[str], upsell: str | None) -> list[LineItem]:
    items = [LineItem(k, 1, menu[k]["price"], menu[k]["cost"]) for k in intent]
    if upsell:
        items.append(LineItem(upsell, 1, menu[upsell]["price"], menu[upsell]["cost"], was_upsell=True))
    return items


def _rating(mood: float, rng: random.Random) -> int:
    return max(1, min(5, round(1 + 2 * (mood + 1) + rng.gauss(0, RATING_NOISE))))


def _result(s: _Session, completed: bool, items: list[LineItem], rating: int | None, review: str) -> OrderResult:
    return OrderResult(persona_id=s.persona.id, completed=completed, turns=len(s.utterances),
                       rating=rating, items=items if completed else [], utterances=s.utterances,
                       review_text=review)


async def _rule_order(profile: Profile, persona: Persona, menu: dict, rng: random.Random) -> OrderResult:
    s = _Session(profile, persona)
    cafe, customer = RuleCafe(profile, menu, rng), RuleCustomer(persona)

    def walkout() -> OrderResult:
        s.add(customer.leave())
        return _result(s, False, [], None, WALKOUT_REVIEW)

    s.add(cafe.greet())
    if s.must_leave():
        return walkout()
    s.add(customer.order())

    upsell = None
    offer = cafe.offer_item(persona.intent) if cafe.will_offer() else None
    if offer:
        s.add(cafe.offer(offer))
        s.nudge(-hidden_rule.pushiness_penalty(persona, profile.upsell_level))
        accepted = hidden_rule.accepts_upsell(persona, profile.upsell_level, rng)
        if s.must_leave():
            return walkout()
        s.add(customer.answer_upsell(offer, accepted))
        upsell = offer if accepted else None
        if accepted:
            s.nudge(hidden_rule.UPSELL_JOY)

    items = _line_items(menu, persona.intent, upsell)
    s.add(cafe.confirm([i.item for i in items], sum(i.price * i.qty for i in items)))
    if s.must_leave():
        return walkout()
    s.add(customer.done())
    rating = _rating(s.mood, rng)
    return _result(s, True, items, rating, REVIEWS[rating])


def _mentioned_addon(text: str, menu: dict) -> str | None:
    low = text.lower()
    for key in addons(menu):
        if display_name(key) in low or key in low:
            return key
    return None


async def _llm_order(profile: Profile, persona: Persona, menu: dict, rng: random.Random) -> OrderResult:
    from dotenv import load_dotenv

    from cafe.sim.cafe_agent import LLMCafe
    from cafe.sim.customer import LLMCustomer
    from kit import llm as kit_llm

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    if not any(os.environ.get(k) for k in kit_llm.LLM_KEYS):
        raise RuntimeError("llm mode needs one of " + ", ".join(kit_llm.LLM_KEYS) + " in .env")
    s = _Session(profile, persona)
    accept = hidden_rule.accepts_upsell(persona, profile.upsell_level, rng)  # decided up front: ground truth
    cafe, customer = LLMCafe(profile, menu), LLMCustomer(persona, accept)

    offered, end, customer_text = None, None, None
    while len(s.utterances) < MAX_LLM_LINES and end is None:
        line = await cafe.reply(customer_text)
        s.add(line)
        if offered is None and (addon := _mentioned_addon(line.text, menu)) and addon not in persona.intent:
            offered = addon  # the first add-on the cafe names is the upsell offer
            s.nudge(-hidden_rule.pushiness_penalty(persona, profile.upsell_level))
            if accept:
                s.nudge(hidden_rule.UPSELL_JOY)
        leave = s.must_leave()
        reply = await customer.reply(line.text, s.mood, len(s.utterances), leave)
        s.add(reply)
        customer_text = reply.text
        # Only the hidden rule decides a walkout; a [LEAVE] the LLM writes on its own is ignored.
        end = "leave" if leave else ("done" if ending(reply.text) == "done" else None)

    if end == "leave":
        return _result(s, False, [], None, WALKOUT_REVIEW)
    items = _line_items(menu, persona.intent, offered if (offered and accept) else None)
    rating = _rating(s.mood, rng)
    out = await kit_llm.client().chat.completions.create(
        model=kit_llm.model(), temperature=0.9,
        messages=[{"role": "system", "content":
                   "Write a one-sentence online review of a cafe visit, in the customer's voice. No quotes."},
                  {"role": "user", "content":
                   f"You gave {rating}/5 stars. You prefer {persona.tone_pref} service and were {persona.mood}. "
                   "Transcript:\n" + "\n".join(f"{u.speaker}: {u.text}" for u in s.utterances)}])
    review = " ".join((out.choices[0].message.content or "").split()) or REVIEWS[rating]
    return _result(s, True, items, rating, review)


async def simulate_order(profile: Profile, persona: Persona, menu: dict, rng: random.Random,
                         mode: Mode = "rule") -> OrderResult:
    """Run one order. `rule` mode is deterministic for a fixed `rng` state and uses no network."""
    if mode == "rule":
        return await _rule_order(profile, persona, menu, rng)
    if mode == "llm":
        return await _llm_order(profile, persona, menu, rng)
    raise ValueError(f"unknown mode {mode!r}")


def main() -> None:
    from cafe.sim.personas import make_personas

    ap = argparse.ArgumentParser(description="Simulate one cafe order and print the transcript.")
    ap.add_argument("--mode", choices=["rule", "llm"], default="rule")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--persona", type=int, default=0, help="index into make_personas(50, seed)")
    ap.add_argument("--profile", choices=["best", "bad", "plain"], default="plain")
    args = ap.parse_args()

    menu = default_menu()
    personas = make_personas(50, args.seed, menu)
    profile = {
        "best": hidden_rule.hidden_best_profile(personas),
        "bad": Profile(version=0, emotion_weights={"angry": 0.9}, pace=1.4, upsell_level=1.0),
        "plain": Profile(version=1, emotion_weights={"confident": 0.6, "joyful": 0.6}),
    }[args.profile]
    persona = personas[args.persona]
    order = asyncio.run(simulate_order(profile, persona, menu, random.Random(args.seed), args.mode))
    print(f"profile: {profile}\npersona: {persona}\n")
    for u in order.utterances:
        dials = " ".join(f"[{k} {v:g}]" for k, v in u.dials.items())
        print(f"{u.speaker:>8}: {dials + ' ' if dials else ''}{u.text}")
    print(f"\ncompleted={order.completed} turns={order.turns} rating={order.rating}")
    print("items: " + ", ".join(f"{i.item}{' (upsell)' if i.was_upsell else ''} ${i.price:.2f}" for i in order.items))
    print(f"review: {order.review_text}")


if __name__ == "__main__":
    main()
