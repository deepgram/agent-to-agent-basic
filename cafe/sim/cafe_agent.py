"""The cafe agent: a system prompt for the LLM (reused later by the live voice cafe) and a rule-mode script."""
from __future__ import annotations

import random

from cafe.contract import Profile, Utterance
from cafe.sim._fixture_menu import addons, display_name
from kit import llm as kit_llm

CATEGORY_ORDER = ("drink", "food", "addon")


def active_emotions(profile: Profile) -> dict[str, float]:
    """The emotions the cafe may use: gain > 0, in a stable order."""
    return {e: g for e, g in sorted(profile.emotion_weights.items()) if g > 0}


def _menu_lines(menu: dict[str, dict]) -> str:
    lines = []
    for category in CATEGORY_ORDER:
        keys = sorted(k for k, v in menu.items() if v.get("category") == category)
        if keys:
            label = "Add-ons" if category == "addon" else category.capitalize() + "s"
            lines.append(f"{label}: " + ", ".join(f"{display_name(k)} ${menu[k]['price']:.2f}" for k in keys))
    return "\n".join(lines)


def _upsell_rule(level: float, menu: dict[str, dict]) -> str:
    extras = ", ".join(display_name(k) for k in addons(menu)) or "an extra"
    if level <= 0:
        return "Never suggest add-ons or extras; just take the order."
    if level >= 1:
        return f"After the customer orders, always suggest exactly one add-on ({extras})."
    return (f"After the customer orders, suggest exactly one add-on ({extras}) on about {round(level * 100)}% "
            "of orders; on the rest, don't suggest anything.")


def cafe_system_prompt(profile: Profile, menu: dict[str, dict]) -> str:
    """The cafe agent's system prompt: menu with prices, the upsell rule and the steering tags with their gains."""
    parts = [
        "You are the barista at a small cafe, taking a customer's order out loud. Keep every reply to one or two "
        "short spoken sentences. Greet the customer, take their order, confirm the items and the total price, "
        "then say goodbye. Only sell what is on the menu, at these prices:",
        _menu_lines(menu),
        _upsell_rule(profile.upsell_level, menu),
    ]
    emotions = active_emotions(profile)
    if emotions:
        parts.append(kit_llm.emotion_rules(list(emotions)))
        parts.append("Use each emotion at exactly this strength, written with its number: "
                     + ", ".join(f"[{e} {g:g}]" for e, g in emotions.items())
                     + ". Use the stronger ones more often.")
    else:
        parts.append("Speak in a plain, neutral way. Never write brackets, emoji, markdown or stage directions.")
    return "\n\n".join(parts)


class RuleCafe:
    """A scripted barista with no LLM: greet, take the order, maybe offer one add-on, confirm the total, close."""

    def __init__(self, profile: Profile, menu: dict[str, dict], rng: random.Random):
        self.profile, self.menu, self.rng = profile, menu, rng
        self.emotions = active_emotions(profile)

    def pick_dials(self) -> dict[str, float]:
        """One emotion chosen with probability proportional to its gain, at that gain, plus the base dials."""
        dials = dict(self.profile.base_dials)
        if self.emotions:
            names = list(self.emotions)
            name = self.rng.choices(names, weights=[self.emotions[n] for n in names])[0]
            dials[name] = self.emotions[name]
        return dials

    def line(self, text: str) -> Utterance:
        return Utterance(speaker="cafe", text=text, dials=self.pick_dials())

    def greet(self) -> Utterance:
        return self.line("Hi there, welcome in! What can I get started for you?")

    def will_offer(self) -> bool:
        return self.rng.random() < self.profile.upsell_level

    def offer_item(self, intent: list[str]) -> str | None:
        options = [k for k in addons(self.menu) if k not in intent]
        return options[0] if options else None

    def offer(self, addon: str) -> Utterance:
        return self.line(f"Great choice. Can I add a {display_name(addon)} to that for "
                         f"${self.menu[addon]['price']:.2f}?")

    def confirm(self, items: list[str], total: float) -> Utterance:
        listed = ", ".join(display_name(k) for k in items)
        return self.line(f"So that's {listed}, coming to ${total:.2f}. Thanks so much, enjoy!")


class LLMCafe:
    """The barista as an LLM, steered by `cafe_system_prompt`. Dials come from the emotion tags it writes."""

    def __init__(self, profile: Profile, menu: dict[str, dict]):
        self.profile, self.menu = profile, menu
        self.emotions = list(active_emotions(profile))
        self.messages = [{"role": "system", "content": cafe_system_prompt(profile, menu)}]
        self.client = kit_llm.client()

    async def reply(self, customer_text: str | None) -> Utterance:
        if customer_text is not None:
            self.messages.append({"role": "user", "content": customer_text})
        else:
            self.messages.append({"role": "user", "content": "(A customer walks up to the counter.)"})
        said = [s async for s in kit_llm.sentences(self.client, self.messages, self.emotions)]
        text = " ".join(t for t, _ in said)
        dials = dict(self.profile.base_dials)
        if said:
            dials.update(said[0][1])
        self.messages.append({"role": "assistant",
                              "content": " ".join(kit_llm.tagged(t, d) for t, d in said)})
        return Utterance(speaker="cafe", text=text, dials=dials)
