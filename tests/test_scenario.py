from biome_sim.habitat import Habitat
from biome_sim.life import LifeSimulation, Species
from biome_sim.replay import advance_to, build_world, report, ticks_at
from biome_sim.scenario import Scenario
from biome_sim.terrain.terrain import Terrain, TerrainParams
from biome_sim.weather import Condition


def test_presets_preserve_the_same_seeded_start_for_unaffected_species() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=51))
    habitat = Habitat.from_terrain(terrain)
    natural = LifeSimulation(habitat, 2026)
    no_foxes = LifeSimulation(habitat, 2026, scenario=Scenario.NO_FOXES)
    assert no_foxes.animals == {
        i: a for i, a in natural.animals.items() if a.species == Species.RABBIT
    }
    assert (
        no_foxes.plants == natural.plants
        and no_foxes.pollination.flowers == natural.pollination.flowers
    )
    assert no_foxes.history[-1].rabbits == natural.history[-1].rabbits
    assert no_foxes.history[-1].foxes == 0
    advance_to(no_foxes, ticks_at("120"))
    assert report(no_foxes, 2026)["animals"]["fox"]["living"] == 0


def test_extended_drought_and_bee_absence_last_as_documented() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=51))
    habitat = Habitat.from_terrain(terrain)
    drought = LifeSimulation(habitat, 2026, scenario=Scenario.DROUGHT)
    assert (
        drought.weather.condition == Condition.DRY
        and drought.weather.moisture_delta < -0.1
    )
    advance_to(drought, ticks_at("100"))
    assert drought.weather.condition == Condition.DRY
    advance_to(drought, ticks_at("105"))
    assert drought.weather.condition == Condition.CLEAR

    no_bees = LifeSimulation(habitat, 2026, scenario=Scenario.NO_BEES)
    assert no_bees.pollination.hives and no_bees.pollination.flowers
    advance_to(no_bees, ticks_at("180"))
    assert not no_bees.pollination.workers and no_bees.pollination.transfers == 0
    assert report(no_bees, 2026)["scenario"] == "no-bees"


def test_no_birds_preserves_fish_founders_and_prevents_coastal_predation() -> None:
    _, natural = build_world(42)
    _, birdless = build_world(42, Scenario.NO_BIRDS)
    assert natural.coastal and birdless.coastal and birdless.aquatic is not None
    assert natural.aquatic.schools == birdless.aquatic.schools
    assert [c.nest for c in natural.coastal.colonies] == [
        c.nest for c in birdless.coastal.colonies
    ]
    assert natural.animals == birdless.animals
    advance_to(birdless, ticks_at("150"))
    assert all(not colony.birds for colony in birdless.coastal.colonies)
    assert not birdless.aquatic.caught and birdless.aquatic.births > 0


def test_permanent_water_keeps_pool_basins_dry_without_changing_founders() -> None:
    _, natural = build_world(2026)
    _, dry = build_world(2026, Scenario.PERMANENT_WATER)
    assert natural.animals == dry.animals and natural.plants == dry.plants
    assert natural.habitat.freshwater == dry.habitat.freshwater
    assert natural.pools.basins.keys() == dry.pools.basins.keys()
    advance_to(dry, ticks_at("66"))
    assert dry.weather.moisture_delta > 0
    assert dry.pools.basins and all(not b.fill for b in dry.pools.basins.values())
    assert not dry.pools.active and not dry.pools.fed_soil and not dry.pools.drinks
    assert dry.stats.drinks > 0
