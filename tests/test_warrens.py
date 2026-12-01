from collections import Counter, defaultdict

from biome_sim.habitat import Ground, Habitat
from biome_sim.life import LifeSimulation, Sex, Species, Thump
from biome_sim.render.models import animal_parts, life_geometry, motion
from biome_sim.terrain.terrain import Terrain, TerrainParams


def test_calm_rabbits_drift_toward_warren_burrow() -> None:
    cells = {
        (x, 0): Ground(
            2,
            0.1,
            0.55,
            tuple((nx, 0) for nx in (x - 1, x + 1) if 0 <= nx < 12),
        )
        for x in range(12)
    }
    habitat = Habitat(2.2, 0, cells, frozenset(), island_ids={c: 0 for c in cells})
    sim = LifeSimulation(habitat, 2026, populate=False)
    sim.burrows.add((0, 0))
    rabbit = sim._add_animal(Species.RABBIT, Sex.FEMALE, (9, 0), adult=True)
    rabbit.hunger = 0.0
    # Deterministic RNG forced below 0.42 so warren cohesion fires reliably
    sim.rng.random = lambda: 0.10  # type: ignore[method-assign]
    sim._decide(rabbit, defaultdict(list), Counter({Species.RABBIT: 1}), [], ())
    assert rabbit.next_cell == (8, 0)


def test_sentinel_rabbit_raises_head_and_emits_thump_ripples() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=33, size=64.0))
    cells = {
        (0, 0): Ground(terrain.surface_height(0.0, 0.0), 0.1, 0.55),
        (1, 0): Ground(terrain.surface_height(2.2, 0.0), 0.1, 0.55),
    }
    habitat = Habitat(2.2, 0, cells, frozenset(), island_ids={(0, 0): 0, (1, 0): 0})
    sim = LifeSimulation(habitat, 2026, populate=False)
    rabbit = sim._add_animal(Species.RABBIT, Sex.MALE, (0, 0), adult=True)
    pose = motion(sim, rabbit, terrain, 0.0)

    baseline: dict[str, list] = defaultdict(list)
    animal_parts(baseline, rabbit, pose, terrain, sim.time, alert=False)
    max_y_calm = max(inst.position[1] for inst in baseline["body"])

    sentinel: dict[str, list] = defaultdict(list)
    animal_parts(sentinel, rabbit, pose, terrain, sim.time, alert=True)
    max_y_alert = max(inst.position[1] for inst in sentinel["body"])
    assert max_y_alert > max_y_calm + 0.05

    sim.ticks = 30
    sim.thumps[(0, 0)] = Thump(tick=28, threat=(1, 0))
    active = life_geometry(sim, terrain, 0.0, underwater=False)
    sim.thumps[(0, 0)] = Thump(tick=0, threat=(1, 0))
    expired = life_geometry(sim, terrain, 0.0, underwater=False)
    assert len(active["body"]) - len(expired["body"]) == 12
