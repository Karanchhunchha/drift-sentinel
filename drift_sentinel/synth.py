"""Seeded synthetic data with optionally injected drift (for demos/tests).

The scenario: a subscription product's user features plus a churn model's
predictions. With ``drift=True`` the current window gets an income shift,
a plan-mix change, a brand-new country, more missing incomes, longer
support notes, and a less confident, worse-calibrated model — the kind of
compound change a monitoring gate should catch.
"""
from __future__ import annotations

import random

from .loaders import Row

_NOTES = [
    "the app works fine for our whole team now",
    "billing question about the latest invoice please",
    "slow loading on the main dashboard this morning",
    "love the new reports, they save us hours weekly",
    "export to csv failed twice in a row yesterday",
    "we need more seats for the growing support team",
    "stuck in a password reset loop since yesterday",
    "great support response, issue resolved quickly",
    "mobile app crashes every time I try to log in",
    "feature request: dark mode for the web dashboard",
]
_LONG_NOTES = [
    "the dashboard has been timing out every morning this week and our whole "
    "team is blocked, please escalate this urgently to engineering",
    "billing charged us twice for the annual plan and finance needs a detailed "
    "explanation plus a corrected invoice before the audit next week",
    "export keeps failing on large datasets and we had to rebuild the report "
    "manually, this is the third time this month it has happened to us",
]


def _choice(rng: random.Random, options: list[tuple[str, float]]) -> str:
    roll = rng.random()
    cumulative = 0.0
    for value, weight in options:
        cumulative += weight
        if roll < cumulative:
            return value
    return options[-1][0]


def generate_dataset(n: int = 2000, *, seed: int = 42, drift: bool = False) -> list[Row]:
    rng = random.Random(seed)
    rows: list[Row] = []
    for _ in range(n):
        if drift:
            age = max(18, min(90, rng.gauss(41, 12)))
            income = None if rng.random() < 0.18 else round(max(8_000, rng.gauss(88_000, 24_000)), 2)
            plan = _choice(rng, [("free", 0.25), ("pro", 0.35), ("team", 0.40)])
            country = _choice(rng, [("IN", 0.45), ("US", 0.25), ("DE", 0.12),
                                    ("GB", 0.08), ("BR", 0.10)])  # BR is unseen
            session = round(max(0.5, rng.gauss(24, 9)), 2)
            note = rng.choice(_LONG_NOTES) if rng.random() < 0.7 else rng.choice(_NOTES)
        else:
            age = max(18, min(90, rng.gauss(38, 11)))
            income = None if rng.random() < 0.03 else round(max(8_000, rng.gauss(62_000, 18_000)), 2)
            plan = _choice(rng, [("free", 0.55), ("pro", 0.32), ("team", 0.13)])
            country = _choice(rng, [("IN", 0.50), ("US", 0.28), ("DE", 0.12), ("GB", 0.10)])
            session = round(max(0.5, rng.gauss(18, 7)), 2)
            note = rng.choice(_NOTES)
        tenure = max(0, int(rng.gauss(20, 12)))

        # Toy churn model: P(churn) from tenure/plan plus a per-user effect
        # the model can see, so a healthy model is roughly calibrated:
        # it predicts the likelier class with confidence = that class's
        # probability (plus small noise).
        p_churn = 0.78 - min(tenure, 48) * 0.016 \
            - (0.22 if plan == "team" else 0.10 if plan == "pro" else 0.0) \
            + rng.gauss(0, 0.12)
        p_churn = min(max(p_churn, 0.03), 0.97)
        true_label = "churn" if rng.random() < p_churn else "retain"
        if drift:
            # Stale model: predictions lag the new population and it is
            # over-confident, so accuracy and calibration both degrade.
            stale_p = min(max(p_churn * 0.55, 0.03), 0.97)
            predicted = "churn" if stale_p >= 0.5 else "retain"
            confidence = round(min(max(rng.gauss(0.86, 0.06), 0.51), 0.99), 4)
        else:
            predicted = "churn" if p_churn >= 0.5 else "retain"
            confidence = round(min(max(max(p_churn, 1 - p_churn)
                                       + rng.gauss(0, 0.02), 0.51), 0.99), 4)

        rows.append({
            "age": round(age, 1),
            "income": income,
            "tenure_months": tenure,
            "session_minutes": session,
            "plan": plan,
            "country": country,
            "support_note": note,
            "predicted_label": predicted,
            "confidence": confidence,
            "true_label": true_label,
        })
    return rows
