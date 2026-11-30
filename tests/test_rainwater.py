from biome_sim.habitat import Ground, Habitat
from biome_sim.life import STEP, Action, LifeSimulation, Sex, Species
from biome_sim.rainwater import Basin
from biome_sim.replay import build_world, report
from biome_sim.scenario import Scenario


def test_rain_pool_drinking_stops_when_shallow_and_routes_return_to_spring() -> None:
    land = {
        (x, 0): Ground(
            3.0, 0.10, 0.56, tuple((n, 0) for n in (x - 1, x + 1) if 0 <= n < 5)
        )
        for x in range(5)
    }
    pool, spring = (1, 0), (4, 0)
    sim = LifeSimulation(Habitat(2.2, 0, land, frozenset({spring})), 57, populate=False)
    sim.pools.basins[pool] = Basin(3.0, 0.22, (((2, 0), 0.08),), fill=0.31)
    foxes = [
        sim._add_animal(Species.FOX, sex, pool, adult=True)
        for sex in (Sex.MALE, Sex.FEMALE, Sex.MALE)
    ]
    for fox in foxes:
        fox.hunger = 0.1
        fox.thirst = 0.64
    sim.step()
    assert sim.stats.drinks == sim.pools.drinks == 2
    assert not sim.pools.active
    assert foxes[-1].next_cell == (2, 0) and foxes[-1].action == Action.DRINK
    assert 0 < sim.pools.fed_soil[(2, 0)] < 0.08

    for _ in range(60):
        sim.pools.step(STEP, rain=1.0, dry=0.0, warmth=0.5)
    assert pool in sim.pools.active
    assert sim.pools.fed_soil[(2, 0)] > 0.03
    for _ in range(600):
        sim.pools.step(STEP, rain=0.0, dry=1.0, warmth=0.8)
    assert not sim.pools.active and not sim.pools.fed_soil
    assert sim.pools.basins[pool].fill == 0


def test_generated_pools_are_seeded_and_drought_starts_below_drinking_depth() -> None:
    _, natural = build_world(2026)
    _, drought = build_world(2026, Scenario.DROUGHT)
    assert natural.pools.active
    assert not drought.pools.active
    assert natural.pools.basins.keys() == drought.pools.basins.keys()
    for _ in range(round(60 / STEP)):
        natural.step()
        drought.step()
    dry = report(drought, 2026)["rain_pools"]
    assert dry["fill"] == [0] * dry["basins"]
    assert not dry["drinkable"] and not dry["drinks"]
    assert report(natural, 2026)["rain_pools"]["drinkable"]
