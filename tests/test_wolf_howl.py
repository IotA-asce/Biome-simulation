from collections import defaultdict
from math import sin

from biome_sim.habitat import Ground, Habitat
from biome_sim.life import STEP, LifeSimulation, Sex, Species
from biome_sim.render.models import animal_parts, life_geometry, motion
from biome_sim.terrain.terrain import Terrain, TerrainParams
from biome_sim.weather import SEASON_LENGTH, daylight


def test_dusk_wolf_howl_raises_snout_and_winter_leaves_snow_tracks() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=33, size=64.0))
    cells = {
        (0, 0): Ground(3.5, 0.1, 0.55),
        (1, 0): Ground(3.5, 0.1, 0.55),
    }
    habitat = Habitat(2.2, 0.0, cells, frozenset(), island_ids={(0, 0): 0, (1, 0): 0})
    sim = LifeSimulation(habitat, 2026, populate=False)
    wolf = sim._add_animal(Species.WOLF, Sex.MALE, (1, 0), adult=True)
    wolf.previous_cell = (0, 0)
    pose = motion(sim, wolf, terrain, 0.0)

    # Pick a bright daytime timestamp vs a dusk timestamp with sin(t*0.65 + wolf.id*1.7) > 0.35
    day_t = next(t for t in range(1, 300) if daylight(float(t)) > 0.75)
    howl_t = next(
        t
        for t in range(120, 500)
        if daylight(float(t)) < 0.45 and sin(float(t) * 0.65 + wolf.id * 1.7) > 0.45
    )

    calm_parts: dict[str, list] = defaultdict(list)
    animal_parts(calm_parts, wolf, pose, terrain, float(day_t))
    max_calm_y = max(inst.position[1] for inst in calm_parts["body"])

    howl_parts: dict[str, list] = defaultdict(list)
    animal_parts(howl_parts, wolf, pose, terrain, float(howl_t))
    max_howl_y = max(inst.position[1] for inst in howl_parts["body"])
    assert max_howl_y > max_calm_y + 0.15

    # Track count: deep winter adds 2 snow tracks compared to no-track wolf (previous_cell == cell)
    sim.ticks = round((SEASON_LENGTH * 0.75) / STEP)
    sim.focus = None
    with_tracks = life_geometry(sim, terrain, 0.0, underwater=False)
    wolf.previous_cell = wolf.cell
    no_tracks = life_geometry(sim, terrain, 0.0, underwater=False)
    assert len(with_tracks["body"]) - len(no_tracks["body"]) == 2
