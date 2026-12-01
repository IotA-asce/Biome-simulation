from biome_sim.habitat import Ground, Habitat
from biome_sim.life import STEP, LifeSimulation, Sex, Species, Traits
from biome_sim.replay import advance_to, build_world, report
from biome_sim.scenario import Scenario
from biome_sim.terrain.terrain import Terrain, TerrainParams


def test_generated_archipelago_retains_viable_islands_with_land_neighbors() -> None:
    terrain = Terrain(TerrainParams(seed=7, grid=61))
    habitat = Habitat.from_terrain(terrain)
    assert len(habitat.island_ids) == len(habitat.land)
    # Every regular neighbor link stays strictly above water
    for cell, ground in habitat.land.items():
        x, z = habitat.position(cell)
        for other in ground.neighbors:
            assert habitat.island_of(cell) == habitat.island_of(other)
            nx, nz = habitat.position(other)
            assert terrain.sample_height((x + nx) * 0.5, (z + nz) * 0.5) > terrain.sea_level_y


def test_strait_crossing_records_biography_and_allopatric_tracking() -> None:
    land = {
        (0, 0): Ground(2.0, 0.1, 0.55, ()),
        (3, 0): Ground(2.0, 0.1, 0.55, ()),
    }
    habitat = Habitat(
        step=2.2,
        origin=0.0,
        land=land,
        freshwater=frozenset(),
        island_ids={(0, 0): 0, (3, 0): 1},
        strait_links={(0, 0): ((3, 0),), (3, 0): ((0, 0),)},
    )
    sim = LifeSimulation(habitat, 19, populate=False)
    explorer = sim._add_animal(Species.RABBIT, Sex.FEMALE, (0, 0), adult=True)
    explorer.traits = Traits(0.85, 0.5, 1.1, 1.2, 0.9, coat=0.80, size=1.0, vision=1.0)
    explorer.hunger = 0.1
    for _ in range(round(20.0 / STEP)):
        sim.step()
        if explorer.biography.crossings > 0:
            break
    assert sim.stats.island_crossings >= 1
    assert explorer.biography.crossings >= 1
    summary = report(sim, 19)
    assert summary["archipelago"]["islands"] == 2
    assert summary["archipelago"]["crossings"] >= 1


def test_notable_lineages_populated_in_replay_report() -> None:
    _, world = build_world(2026, Scenario.NATURAL)
    advance_to(world, round(360.0 / STEP))
    summary = report(world, 2026)
    assert summary["notable_lineages"]
    top = summary["notable_lineages"][0]
    assert top["score"] >= 3 and top["species"] in {"rabbit", "fox", "wolf"}
