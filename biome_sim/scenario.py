"""Named starting conditions for comparing ecosystem dependencies."""

from enum import StrEnum


class Scenario(StrEnum):
    NATURAL = "natural"
    DROUGHT = "drought"
    NO_FOXES = "no-foxes"
    NO_BEES = "no-bees"
    NO_BIRDS = "no-birds"
    NO_HAWKS = "no-hawks"
    PERMANENT_WATER = "permanent-water"

    @property
    def label(self) -> str:
        return {
            Scenario.NATURAL: "Natural",
            Scenario.DROUGHT: "Extended early drought",
            Scenario.NO_FOXES: "No foxes",
            Scenario.NO_BEES: "No bees",
            Scenario.NO_BIRDS: "No coastal birds",
            Scenario.NO_HAWKS: "No island hawks",
            Scenario.PERMANENT_WATER: "Permanent freshwater only",
        }[self]
