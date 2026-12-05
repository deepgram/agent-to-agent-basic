"""The customer side. Mood always comes from `hidden_rule`, never from an LLM, so the ground truth stays fixed."""
from __future__ import annotations

import re

from cafe.contract import Persona, Utterance
from cafe.sim._fixture_menu import display_name
from kit import llm as kit_llm

END_TAG = re.compile(r"\[(DONE|LEAVE)\]", re.I)


def mood_words(mood: float, turns: int, patience: int) -> str:
    """The customer's current state, in words, for the LLM customer's prompt."""
    if mood < -0.3:
        feel = "You're annoyed and close to walking out."
    elif mood < 0.1:
        feel = "You're getting impatient."
    elif mood < 0.5:
        feel = "You're fine, nothing special."
    else:
        feel = "You're in a good mood and enjoying this."
    if turns >= patience - 2:
        feel += " This is taking too long."
    return feel


def _listing(items: list[str]) -> str:
    names = [display_name(k) for k in items]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


class RuleCustomer:
    """A scripted customer: states their intent, answers the upsell (decided beforehand), and finishes."""

    def __init__(self, persona: Persona):
        self.persona = persona

    def order(self) -> Utterance:
        return Utterance("customer", f"Hi, can I get a {_listing(self.persona.intent)}, please?")

    def answer_upsell(self, addon: str, accept: bool) -> Utterance:
        if accept:
            return Utterance("customer", f"Sure, add the {display_name(addon)}.")
        return Utterance("customer", "No thanks, just that.")

    def done(self) -> Utterance:
        return Utterance("customer", "Thanks! [DONE]")

    def leave(self) -> Utterance:
        return Utterance("customer", "You know what, forget it. [LEAVE]")


class LLMCustomer:
    """An LLM playing the persona. It only decides the words: whether it buys the add-on and when it walks out
    are decided by the simulator and passed in."""

    def __init__(self, persona: Persona, accept_upsell: bool):
        self.persona = persona
        p = persona
        self.base = (
            f"You are a customer at a cafe counter, talking to the barista out loud. You came in for: "
            f"{_listing(p.intent)}. Your budget is {p.budget}. Your mood today is {p.mood}. "
            f"If the barista suggests an extra or add-on, you will "
            f"{'accept it' if accept_upsell else 'politely decline it'}. "
            "Reply with one short spoken sentence, no brackets or stage directions. When your order is complete "
            "and the barista has told you the total, thank them and end your line with [DONE]."
        )
        self.messages: list[dict] = []
        self.client = kit_llm.client()

    async def reply(self, cafe_text: str, mood: float, turns: int, must_leave: bool) -> Utterance:
        self.messages.append({"role": "user", "content": cafe_text})
        system = self.base + " " + mood_words(mood, turns, self.persona.patience)
        if must_leave:
            system += " You've had enough: say you're leaving, and end your line with [LEAVE]."
        out = await self.client.chat.completions.create(
            model=kit_llm.model(), temperature=0.9,
            messages=[{"role": "system", "content": system}, *self.messages])
        text = (out.choices[0].message.content or "").strip()
        if must_leave and not END_TAG.search(text):
            text += " [LEAVE]"
        self.messages.append({"role": "assistant", "content": text})
        return Utterance("customer", text)


def ending(text: str) -> str | None:
    """"done", "leave" or None, from a customer line's end tag."""
    m = END_TAG.search(text)
    return m.group(1).lower() if m else None
