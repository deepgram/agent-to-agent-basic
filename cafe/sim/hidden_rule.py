"""How synthetic customers *really* react to the cafe agent's steering.

This is the ground truth of the simulation. The review agent never sees it: it only sees ratings, walkouts,
items and the dials each line was spoken with. Everything here is deterministic given an rng, and all the
knobs are named constants so they can be tuned in one place.

Model, per persona:
- Each `tone_pref` has an ideal set of emotions (with gains), an ideal pace and an upsell tolerance (`IDEALS`).
- Every cafe line moves the customer's mood by `line_reaction(...)`, from -1 to +1: emotions in the ideal set
  score by how close their gain is to the ideal; other emotions cost a little (negative ones cost a lot);
  pace costs the squared distance from the ideal pace. Accent and character dials are neutral.
- Mood modifiers: `rushed` wants a faster pace and loses mood on every line past turn 6; `grumpy` dislikes
  `playful_animated` and `excited` above 0.4.
- Upselling: acceptance rises with openness and budget and collapses above the persona's tolerance. Offering
  above tolerance also costs mood (`pushiness_penalty`); taking an add-on they wanted lifts it (`UPSELL_JOY`).
"""
from __future__ import annotations

import math
import random
from collections import Counter

from cafe.contract import Persona, Profile

# tone_pref -> (ideal emotion gains, ideal pace, upsell level they tolerate)
IDEALS: dict[str, tuple[dict[str, float], float, float]] = {
    "warm": ({"affectionate": 0.6, "sympathetic": 0.6}, 0.95, 0.6),
    "efficient": ({"confident": 0.7}, 1.15, 0.3),
    "playful": ({"playful_animated": 0.7, "humorous": 0.5}, 1.05, 0.7),
    "calm": ({"serene": 0.6}, 0.85, 0.4),
}

# The 30 emotion dials from STEERING.md section 9. Anything else (accents, characters) is neutral here.
EMOTIONS = frozenset({
    "affectionate", "aggressive", "amazed", "angry", "apologetic", "confident", "curious", "elated",
    "enthusiastic", "enunciate", "excited", "flirtatious", "frustrated", "humorous", "joyful", "panicked",
    "playful_animated", "playful_chill", "sad", "sarcastic", "serene", "skeptical", "sympathetic", "terrified",
    "tired", "whisper", "angry_wow", "whisper_wow", "serene_wow", "laugh_wow",
})
NEGATIVE = frozenset({
    "aggressive", "angry", "angry_wow", "frustrated", "panicked", "sad", "sarcastic", "skeptical", "terrified",
    "tired",
})

MATCH_SLOPE = 1.5          # in-ideal emotion scores 1 - MATCH_SLOPE * |gain - ideal|
OFF_PENALTY = 0.15         # a pleasant emotion outside the ideal set costs OFF_PENALTY * gain
NEGATIVE_PENALTY = 1.5     # a negative emotion outside the ideal set costs NEGATIVE_PENALTY * gain
EMOTION_WEIGHT = 0.8       # emotion term's share of a line's reaction
PACE_K = 2.5               # pace term = -PACE_K * (pace - ideal_pace) ** 2

RUSHED_PACE_BONUS = 0.1
RUSHED_TURN_LIMIT = 6
RUSHED_TURN_PENALTY = 0.15  # mood lost per line past RUSHED_TURN_LIMIT
GRUMPY_DISLIKES = frozenset({"playful_animated", "excited"})
GRUMPY_LIMIT = 0.4
GRUMPY_PENALTY = 0.6

BUDGET_FACTOR = {"low": 0.6, "medium": 0.9, "high": 1.0}
ACCEPT_BASE = 0.3           # within tolerance: p = ACCEPT_BASE + (1 - ACCEPT_BASE) * openness * BUDGET_FACTOR
OVER_TOLERANCE_DROP = 3.0   # acceptance multiplier = max(0, 1 - OVER_TOLERANCE_DROP * (level - tolerance))
PUSHY_PENALTY = 0.4         # mood lost when an add-on is offered = PUSHY_PENALTY * (level - tolerance)
UPSELL_JOY = 0.15           # mood gained when the customer takes an add-on they wanted

MAX_EMOTIONS = 5            # contract: at most 5 emotions with gain > 0
GAIN_GRID = [round(i * 0.05, 2) for i in range(21)]


def ideal(persona: Persona) -> tuple[dict[str, float], float, float]:
    """(ideal emotion gains, ideal pace, upsell tolerance) for this persona, with mood modifiers applied."""
    emotions, pace, tolerance = IDEALS[persona.tone_pref]
    if persona.mood == "rushed":
        pace += RUSHED_PACE_BONUS
    return dict(emotions), pace, tolerance


def _emotion_score(persona: Persona, name: str, gain: float) -> float:
    """What one emotion dial at `gain` is worth to this persona (unclamped)."""
    if name not in EMOTIONS or gain <= 0:
        return 0.0
    emotions, _, _ = ideal(persona)
    if name in emotions:
        score = 1.0 - MATCH_SLOPE * abs(gain - emotions[name])
    elif name in NEGATIVE:
        score = -NEGATIVE_PENALTY * gain
    else:
        score = -OFF_PENALTY * gain
    if persona.mood == "grumpy" and name in GRUMPY_DISLIKES and gain > GRUMPY_LIMIT:
        score -= GRUMPY_PENALTY
    return score


def line_reaction(persona: Persona, dials: dict[str, float], pace: float) -> float:
    """Mood change (-1..+1) for one cafe line spoken with `dials` at `pace`."""
    _, ideal_pace, _ = ideal(persona)
    emotion = sum(_emotion_score(persona, name, gain) for name, gain in dials.items())
    emotion = max(-1.0, min(1.0, emotion))
    reaction = EMOTION_WEIGHT * emotion - PACE_K * (pace - ideal_pace) ** 2
    return max(-1.0, min(1.0, reaction))


def turn_penalty(persona: Persona, turn: int) -> float:
    """Mood lost when line number `turn` (1-based) is spoken: rushed customers hate long conversations."""
    if persona.mood == "rushed" and turn > RUSHED_TURN_LIMIT:
        return RUSHED_TURN_PENALTY
    return 0.0


def upsell_probability(persona: Persona, upsell_level: float) -> float:
    _, _, tolerance = ideal(persona)
    p = ACCEPT_BASE + (1 - ACCEPT_BASE) * persona.upsell_openness * BUDGET_FACTOR[persona.budget]
    if upsell_level > tolerance:
        p *= max(0.0, 1.0 - OVER_TOLERANCE_DROP * (upsell_level - tolerance))
    return max(0.0, min(1.0, p))


def accepts_upsell(persona: Persona, upsell_level: float, rng: random.Random) -> bool:
    """Whether the customer takes an offered add-on. Always draws exactly one number from `rng`."""
    return rng.random() < upsell_probability(persona, upsell_level)


def pushiness_penalty(persona: Persona, upsell_level: float) -> float:
    """Mood lost when an add-on is offered by a cafe pushing harder than this persona tolerates."""
    _, _, tolerance = ideal(persona)
    return PUSHY_PENALTY * max(0.0, upsell_level - tolerance)


# ---- the best profile for a persona mix ---------------------------------------------------------------


def expected_emotion_score(weights: dict[str, float], groups: Counter) -> float:
    """Mean emotion term over a persona mix, for a cafe that picks one emotion per line with
    probability proportional to its gain (as the rule cafe does)."""
    live = {e: g for e, g in weights.items() if g > 0}
    total_gain = sum(live.values())
    if not total_gain:
        return 0.0
    n = sum(groups.values())
    score = 0.0
    for (mood, tone), count in groups.items():
        persona = _representative(mood, tone)
        line = sum(g / total_gain * max(-1.0, min(1.0, _emotion_score(persona, e, g))) for e, g in live.items())
        score += count * line
    return score / n


def _representative(mood: str, tone: str) -> Persona:
    # Only tone_pref and mood affect the emotion term, so one stand-in persona per (mood, tone) is enough.
    return Persona(id=0, budget="medium", patience=10, mood=mood, tone_pref=tone, upsell_openness=0.5, intent=[])


def _optimise_weights(groups: Counter, candidates: list[str], start: dict[str, float]) -> dict[str, float]:
    weights = {e: start.get(e, 0.0) for e in candidates}
    best = expected_emotion_score(weights, groups)
    for _ in range(20):
        improved = False
        for e in candidates:
            for g in GAIN_GRID:
                trial = {**weights, e: g}
                score = expected_emotion_score(trial, groups)
                if score > best + 1e-12:
                    weights, best, improved = trial, score, True
        if not improved:
            break
    return weights


def hidden_best_profile(personas: list[Persona]) -> Profile:
    """The profile the hidden rule rewards most for this persona mix.

    - pace: the mean ideal pace (the optimum of the squared pace penalty);
    - upsell_level: the mean tolerance (pushes as hard as the average customer accepts);
    - emotion_weights: coordinate ascent on the expected emotion term over the ideal emotions, starting from
      the ideal gains, keeping at most MAX_EMOTIONS. Rounded to 2 decimals.
    """
    if not personas:
        return Profile(version=0)
    groups = Counter((p.mood, p.tone_pref) for p in personas)
    candidates = sorted({e for p in personas for e in ideal(p)[0]})
    start: dict[str, float] = {}
    for p in personas:
        start.update(ideal(p)[0])
    weights = _optimise_weights(groups, candidates, start)
    while sum(1 for g in weights.values() if g > 0) > MAX_EMOTIONS:
        # Drop the emotion whose removal costs least, then re-optimise the rest.
        live = [e for e in candidates if weights[e] > 0]
        drop = max(live, key=lambda e: (expected_emotion_score({**weights, e: 0.0}, groups), e))
        candidates = [e for e in candidates if e != drop]
        weights = _optimise_weights(groups, candidates, {e: weights[e] for e in candidates})
    pace = sum(ideal(p)[1] for p in personas) / len(personas)
    upsell = sum(ideal(p)[2] for p in personas) / len(personas)
    return Profile(
        version=0,
        emotion_weights={e: round(g, 2) for e, g in sorted(weights.items()) if g > 0},
        pace=round(pace, 2),
        upsell_level=round(upsell, 2),
    )


def profile_distance(a: Profile, b: Profile) -> float:
    """Euclidean distance over emotion gains (missing = 0), pace and upsell_level. Ignores voice and base_dials."""
    keys = set(a.emotion_weights) | set(b.emotion_weights)
    sq = sum((a.emotion_weights.get(k, 0.0) - b.emotion_weights.get(k, 0.0)) ** 2 for k in keys)
    sq += (a.pace - b.pace) ** 2 + (a.upsell_level - b.upsell_level) ** 2
    return math.sqrt(sq)
