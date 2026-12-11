"""Standard benchmark settings used by PMOCO, EMNH and WE (reference/ideal points for HV)."""
from __future__ import annotations

# (problem, n_obj, n) -> (reference point value, ideal point value), same value per objective.
# TSP objectives are minimised (ideal 0); KP objectives are maximised.
HV_POINTS = {
    ("tsp", 2, 20): (20.0, 0.0), ("tsp", 2, 50): (35.0, 0.0), ("tsp", 2, 100): (65.0, 0.0),
    ("tsp", 3, 20): (20.0, 0.0), ("tsp", 3, 50): (35.0, 0.0), ("tsp", 3, 100): (65.0, 0.0),
    ("kp", 2, 50): (5.0, 30.0), ("kp", 2, 100): (20.0, 50.0), ("kp", 2, 200): (30.0, 75.0),
}

# Number of evaluation preferences: 101 evenly spaced weights for 2 objectives,
# simplex lattice with 13 divisions (105 weights) for 3 objectives.
N_PREFS = {2: 101, 3: 13, 4: 6}


def hv_points(problem: str, n_obj: int, n: int):
    try:
        ref, ideal = HV_POINTS[(problem, n_obj, n)]
    except KeyError as e:
        raise KeyError(f"no standard HV reference point for {problem} M={n_obj} n={n}; pass --ref/--ideal") from e
    return [ref] * n_obj, [ideal] * n_obj
