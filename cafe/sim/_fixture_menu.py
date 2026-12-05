"""A stand-in menu for the simulator until Task A's `cafe/menu.json` lands.

`default_menu()` prefers the real `cafe/menu.json` (read as plain JSON, so this package doesn't depend on
Task A's code) and falls back to `FIXTURE_MENU`. Shape: key -> {"price", "cost", "category"}, with category
drink | food | addon.
"""
from __future__ import annotations

import json
from pathlib import Path

MENU_JSON = Path(__file__).resolve().parent.parent / "menu.json"

FIXTURE_MENU: dict[str, dict] = {
    "drip_coffee":   {"price": 2.75, "cost": 0.35, "category": "drink"},
    "latte":         {"price": 4.75, "cost": 1.20, "category": "drink"},
    "cappuccino":    {"price": 4.50, "cost": 1.10, "category": "drink"},
    "cold_brew":     {"price": 4.25, "cost": 0.80, "category": "drink"},
    "chai_latte":    {"price": 4.25, "cost": 1.00, "category": "drink"},
    "croissant":     {"price": 3.50, "cost": 1.80, "category": "food"},
    "muffin":        {"price": 3.25, "cost": 1.50, "category": "food"},
    "bagel":         {"price": 3.00, "cost": 1.20, "category": "food"},
    "sandwich":      {"price": 8.50, "cost": 5.50, "category": "food"},
    "extra_shot":    {"price": 0.90, "cost": 0.15, "category": "addon"},
    "vanilla_syrup": {"price": 0.75, "cost": 0.08, "category": "addon"},
    "oat_milk":      {"price": 0.80, "cost": 0.25, "category": "addon"},
    "whipped_cream": {"price": 0.60, "cost": 0.10, "category": "addon"},
    "cookie":        {"price": 2.00, "cost": 0.60, "category": "addon"},
}


def default_menu() -> dict[str, dict]:
    if MENU_JSON.exists():
        return json.loads(MENU_JSON.read_text(encoding="utf-8"))
    return {k: dict(v) for k, v in FIXTURE_MENU.items()}


def display_name(key: str) -> str:
    return key.replace("_", " ")


def addons(menu: dict[str, dict]) -> list[str]:
    """Add-on keys, highest margin first (ties by key, so the order is stable)."""
    keys = [k for k, v in menu.items() if v.get("category") == "addon"]
    return sorted(keys, key=lambda k: (-(menu[k]["price"] - menu[k]["cost"]), k))
