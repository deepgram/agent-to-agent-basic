"""Task B: synthetic customers, the hidden reaction rule, and text-only cafe conversations."""
from cafe.sim.cafe_agent import cafe_system_prompt
from cafe.sim.hidden_rule import hidden_best_profile, profile_distance
from cafe.sim.personas import make_personas
from cafe.sim.simulate import simulate_order

__all__ = ["cafe_system_prompt", "hidden_best_profile", "make_personas", "profile_distance", "simulate_order"]
