"""Repeatable population comparisons across a list of generated worlds."""

from __future__ import annotations

from itertools import chain

from biome_sim.life import STEP, LifeSimulation, Species
from biome_sim.replay import advance_to, build_world, report
from biome_sim.scenario import Scenario

AUDIT_INTERVAL = 2


def parse_seeds(text: str) -> list[int]:
    return [int(item.strip()) & 0xFFFFFFFF for item in text.split(",")]


def populations(sim: LifeSimulation) -> dict[str, int]:
    return {
        "rabbits": sum(a.species == Species.RABBIT for a in sim.animals.values()),
        "foxes": sum(a.species == Species.FOX for a in sim.animals.values()),
        "wolves": sum(a.species == Species.WOLF for a in sim.animals.values()),
        "bees": len(sim.pollination.workers),
        "birds": sum(len(colony.birds) for colony in sim.coastal.colonies)
        if sim.coastal
        else 0,
        "frogs": sim.wetlands.living,
        "fish": sum(len(school.fish) for school in sim.aquatic.schools)
        if sim.aquatic
        else 0,
        "hawks": len(sim.hawks.hawks) if sim.hawks else 0,
    }


def run_seed(seed: int, target: int, scenario: Scenario) -> dict[str, object]:
    _, sim = build_world(seed, scenario)
    initial = populations(sim)
    peaks = dict(initial)
    first_observed_absence: dict[str, float | None] = dict.fromkeys(initial)
    interval = round(AUDIT_INTERVAL / STEP)
    for checkpoint in chain(range(interval, target, interval), (target,)):
        advance_to(sim, checkpoint)
        for species, count in populations(sim).items():
            if (
                not count
                and initial[species]
                and first_observed_absence[species] is None
            ):
                first_observed_absence[species] = sim.time
            peaks[species] = max(peaks[species], count)
    return {
        "seed": seed,
        "initial": initial,
        "peaks": peaks,
        "first_observed_absence": first_observed_absence,
        "final": populations(sim),
        "report": report(sim, seed),
    }


def compare(
    seeds: list[int], target: int, scenario: Scenario = Scenario.NATURAL
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "scenario": scenario,
        "tick": target,
        "simulation_seconds": target * STEP,
        "sample_interval_seconds": AUDIT_INTERVAL,
        "runs": [run_seed(seed, target, scenario) for seed in seeds],
    }


def comparison_table(summary: dict[str, object]) -> str:
    runs = summary["runs"]
    assert isinstance(runs, list)
    headings = (
        "Seed",
        "Rabbits",
        "Foxes",
        "Bees",
        "Fish",
        "Birds",
        "Frogs",
        "Hunts",
        "Scavenged",
    )
    rows = [headings]
    for run in runs:
        final = run["final"]
        detail = run["report"]
        rows.append(
            tuple(
                map(
                    str,
                    (
                        run["seed"],
                        final["rabbits"],
                        final["foxes"],
                        final["bees"],
                        final["fish"],
                        final["birds"],
                        final["frogs"],
                        detail["animals"]["rabbit"]["deaths"]["predation"],
                        detail["carrion"]["scavenged"],
                    ),
                )
            )
        )
    sizes = [max(map(len, column)) for column in zip(*rows)]
    lines = [
        f"{Scenario(summary['scenario']).label} · Populations after {summary['simulation_seconds']:g} simulated seconds",
        "",
    ]
    lines.extend(
        "  ".join(value.rjust(width) for value, width in zip(row, sizes))
        for row in rows
    )
    coexist = sum(
        run["final"]["rabbits"] > 0 and run["final"]["foxes"] > 0 for run in runs
    )
    lines.extend(("", f"Rabbits and foxes present in {coexist} of {len(runs)} runs."))
    return "\n".join(lines)
