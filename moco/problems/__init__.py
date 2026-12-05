from .mokp import MOKP
from .motsp import MOTSP


def make_problem(name: str, n_obj: int):
    if name == "tsp":
        return MOTSP(n_obj=n_obj)
    if name == "kp":
        return MOKP(n_obj=n_obj)
    raise ValueError(f"unknown problem {name!r}; expected 'tsp' or 'kp'")


__all__ = ["MOKP", "MOTSP", "make_problem"]
