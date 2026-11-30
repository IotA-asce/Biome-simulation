"""Named starting conditions for comparing ecosystem dependencies."""

from enum import StrEnum


class Scenario(StrEnum):
    NATURAL = "natural"
    DROUGHT = "drought"
    NO_FOXES = "no-foxes"
    NO_BEES = "no-bees"

    @property
    def label(self) -> str:
        return {
            Scenario.NATURAL: "Natural",
            Scenario.DROUGHT: "Extended early drought",
            Scenario.NO_FOXES: "No foxes",
            Scenario.NO_BEES: "No bees",
        }[self]
