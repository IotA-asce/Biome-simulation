from biome_sim.habitat import Ground, Habitat
from biome_sim.life import STEP, LifeSimulation
from biome_sim.render.models import life_geometry
from biome_sim.terrain.terrain import Terrain, TerrainParams
from biome_sim.weather import SEASON_LENGTH


def test_frozen_winter_straits_emit_ice_floes_only_in_winter() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=33, size=64.0))
    cells = {
        (0, 0): Ground(2.0, 0.1, 0.55),
        (3, 0): Ground(2.0, 0.1, 0.55),
    }
    habitat = Habitat(
        2.2,
        0.0,
        cells,
        frozenset(),
        island_ids={(0, 0): 0, (3, 0): 1},
        strait_links={(0, 0): ((3, 0),), (3, 0): ((0, 0),)},
    )
    sim = LifeSimulation(habitat, 2026, populate=False)

    # Spring/Summer (frost == 0.0): no strait ice floes
    sim.ticks = round(22.5 / STEP)
    summer = life_geometry(sim, terrain, 0.0, underwater=False)

    # Deep Winter (frost == 1.0): 5 ice floes across the single deduplicated strait edge
    sim.ticks = round((SEASON_LENGTH * 0.75) / STEP)
    winter = life_geometry(sim, terrain, 0.0, underwater=False)

    assert len(winter["rock"]) - len(summer["rock"]) == 5
