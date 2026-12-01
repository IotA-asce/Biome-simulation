from __future__ import annotations

import time
from collections import Counter

import pytest

from biome_sim.life import RULES, STEP, Species
from biome_sim.replay import advance_to, build_world


@pytest.mark.parametrize("seed", [2026, 14])
def test_scaled_carrying_capacities_populate_rich_continent(seed: int) -> None:
    _terrain, sim = build_world(seed)
    counts = Counter(a.species for a in sim.animals.values())
    assert counts[Species.RABBIT] >= 60
    assert counts[Species.FOX] >= 8
    assert counts[Species.WOLF] >= 4
    assert len(sim.burrows) >= 35
    assert sim.aquatic is not None and len(sim.aquatic.schools) >= 10
    assert sum(len(s.fish) for s in sim.aquatic.schools) >= 100
    assert sim.coastal is not None and len(sim.coastal.colonies) >= 4
    assert sim.hawks is not None and len(sim.hawks.hawks) >= 3
    assert len(sim.pollination.hives) >= 6
    assert len(sim.berries.bushes) >= 45


def test_scaled_world_is_deterministic_and_within_caps() -> None:
    _, s1 = build_world(2026)
    _, s2 = build_world(2026)
    advance_to(s1, 240)
    advance_to(s2, 240)
    assert s1.animals == s2.animals
    assert s1.plants == s2.plants
    assert s1.stats == s2.stats

    counts = Counter(a.species for a in s1.animals.values())
    for sp, rules in RULES.items():
        assert counts[sp] <= rules.maximum_population


def test_scaled_world_sixty_second_step_throughput() -> None:
    _, sim = build_world(2026)
    t0 = time.perf_counter()
    advance_to(sim, round(60.0 / STEP))
    elapsed = time.perf_counter() - t0
    assert elapsed < 4.0
