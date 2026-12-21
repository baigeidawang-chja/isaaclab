"""Sealed outcomes live only on the offline evaluator side. No selector imports."""
from dataclasses import dataclass


@dataclass(frozen=True)
class World:
    label: str
    passable: frozenset
    historical: str = "none"
    initial: str = "probe"

    def feedback(self, side, local_tick, started):
        if local_tick != 79 or (side != "C" and not started):
            raise ValueError("feedback_not_visible")
        return side not in self.passable


WORLDS = {
    "E1": World("E1", frozenset("C"), initial="normal"),
    "E2": World("E2", frozenset("C"), initial="short"),
    "E3": World("E3", frozenset("L")),
    "E4": World("E4", frozenset("R")),
    "E5": World("E5", frozenset()),
    "E6": World("E6", frozenset("R"), "prior"),
    "stale": World("stale", frozenset("R"), "wrong_version"),
    "opposite": World("opposite", frozenset("L"), "prior"),
}
