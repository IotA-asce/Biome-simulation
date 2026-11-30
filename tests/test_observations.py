from biome_sim.habitat import Ground, Habitat
from biome_sim.life import STEP, LifeSimulation, Sex, Species
from biome_sim.observations import HISTORY_SECONDS, SAMPLE_SECONDS
from biome_sim.pollination import Bloom
from biome_sim.replay import advance_to, build_world
from biome_sim.terrain.terrain import Terrain, TerrainParams


def test_history_changes_at_simulation_sample_boundaries() -> None:
    cell = (0, 0)
    sim = LifeSimulation(
        Habitat(2.2, 0, {cell: Ground(2, 0.1, 0.52)}, frozenset()), 1, populate=False
    )
    assert len(sim.history) == 1 and sim.history[-1].second == 0
    rabbit = sim._add_animal(Species.RABBIT, Sex.FEMALE, cell, adult=True)
    rabbit.lifespan = rabbit.age + 3
    interval = round(SAMPLE_SECONDS / STEP)
    for _ in range(interval - 1):
        sim.step()
    assert len(sim.history) == 1
    sim.step()
    assert sim.history[-1].second == SAMPLE_SECONDS
    assert sim.history[-1].rabbits == 1
    for _ in range(interval):
        sim.step()
    assert sim.history[-1].second == 2 * SAMPLE_SECONDS
    assert sim.history[-1].rabbits == 0


def test_history_memory_is_bounded_and_world_starts_fresh() -> None:
    habitat = Habitat(2.2, 0, {}, frozenset())
    sim = LifeSimulation(habitat, 1, populate=False)
    for _ in range(round((HISTORY_SECONDS + 3 * SAMPLE_SECONDS) / STEP)):
        sim.step()
    assert len(sim.history) == HISTORY_SECONDS // SAMPLE_SECONDS + 1
    assert sim.history[-1].second - sim.history[0].second == HISTORY_SECONDS
    new_world = LifeSimulation(habitat, 7, populate=False)
    assert [sample.second for sample in new_world.history] == [0]


def test_history_samples_flowering_active_workers_and_fish() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=41))
    sim = LifeSimulation(Habitat.from_terrain(terrain), 2026, terrain=terrain)
    sample = sim.history[-1]
    assert sample.bees_outside == 0
    assert (
        sample.open_flowers
        == sum(p.stage == Bloom.OPEN for p in sim.pollination.flowers.values())
        > 0
    )
    assert sim.aquatic is not None
    assert sample.fish == sum(len(school.fish) for school in sim.aquatic.schools) > 0
    for _ in range(round(SAMPLE_SECONDS / STEP)):
        sim.step()
    sample = sim.history[-1]
    active = sum(
        bee.destination is not None or bee.cell != bee.home
        for bee in sim.pollination.workers.values()
    )
    assert sample.bees_outside == active > 0


def test_wetland_and_coast_counts_are_sampled_on_the_fixed_history_interval() -> None:
    _, world = build_world(2026)
    assert world.history[0].second == 0
    advance_to(world, round(36 / STEP))
    sample = world.history[-1]
    assert sample.second == 36
    assert sample.tadpoles == world.wetlands.tadpoles > 0
    assert sample.frogs == world.wetlands.living > 0
    assert sample.wet_pools == len(world.pools.active) > 0
    assert sample.occupied_nests == len(world.coastal.colonies) > 0
    assert sample.birds == sum(len(colony.birds) for colony in world.coastal.colonies)
    assert sample.fish == sum(len(school.fish) for school in world.aquatic.schools)
    assert len(world.history) == 19
