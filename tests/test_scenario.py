from biome_sim.habitat import Habitat
from biome_sim.life import LifeSimulation, Species
from biome_sim.replay import advance_to, report, ticks_at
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
