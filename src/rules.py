"""Simplified water quality rules for this project (not an official CPCB scheme)."""

CLASS_NAMES = ["Good", "Moderate", "Poor", "Critically Polluted"]


def score_bod(bod):
    if bod <= 3:
        return 0
    if bod <= 6:
        return 1
    if bod <= 30:
        return 2
    return 3


def score_do(dissolved_oxygen):
    # For dissolved oxygen, higher is better
    if dissolved_oxygen >= 6:
        return 0
    if dissolved_oxygen >= 5:
        return 1
    if dissolved_oxygen >= 4:
        return 2
    return 3


def score_ph(ph):
    if 6.5 <= ph <= 8.5:
        return 0
    if 6.0 <= ph <= 9.0:
        return 1
    if 5.5 <= ph <= 9.5:
        return 2
    return 3


def score_nitrates(nitrates):
    if nitrates <= 10:
        return 0
    if nitrates <= 20:
        return 1
    if nitrates <= 45:
        return 2
    return 3


def score_reading(bod, dissolved_oxygen, ph, nitrates):
    return {
        "BOD": score_bod(bod),
        "Dissolved oxygen": score_do(dissolved_oxygen),
        "pH": score_ph(ph),
        "Nitrates": score_nitrates(nitrates),
    }


def classify(bod, dissolved_oxygen, ph, nitrates):
    scores = score_reading(bod, dissolved_oxygen, ph, nitrates)
    return CLASS_NAMES[max(scores.values())]


def worst_parameters(bod, dissolved_oxygen, ph, nitrates):
    scores = score_reading(bod, dissolved_oxygen, ph, nitrates)
    worst = max(scores.values())
    if worst == 0:
        return []
    return [name for name, score in scores.items() if score == worst]


if __name__ == "__main__":
    # Quick test: bod, dissolved oxygen, pH, nitrates
    for reading in [(8, 5.5, 7.2, 15), (3, 6, 8.5, 10)]:
        print(reading, classify(*reading), worst_parameters(*reading))
        