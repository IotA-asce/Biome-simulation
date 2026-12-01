from biome_sim.habitat import Ground, Habitat
from biome_sim.life import STEP, Action, LifeSimulation, Sex, Species
from biome_sim.replay import advance_to, build_world, report
from biome_sim.scenario import Scenario
from biome_sim.weather import Weather
from biome_sim.wildfire import MAX_FIRE_CELLS, WildfireField


def test_wildfire_spread_stays_bounded_and_rain_extinguishes_to_fertile_ash() -> None:
    cells = {
        (x, z): Ground(3.0, 0.1, 0.40) for x in range(8) for z in range(8)
    }
    neighbors = {
        c: tuple((nx, nz) for nx, nz in ((c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1)) if (nx, nz) in cells)
        for c in cells
    }
    land = {c: Ground(3.0, 0.1, 0.40, neighbors[c]) for c in cells}
    habitat = Habitat(2.2, 0.0, land, frozenset())
    fire = WildfireField(habitat, 2026)
    assert fire.ignite((3, 3))
    weather = Weather(2026)
    weather.dry = 0.90
    weather.rain = 0.0
    for _ in range(120):
        fire.step(0.25, weather, warmth=0.75)
        assert len(fire.burning) <= MAX_FIRE_CELLS

    weather.rain = 0.85
    for _ in range(40):
        fire.step(0.25, weather, warmth=0.45)
    assert not fire.burning
    assert fire.ash
    sample_ash = next(iter(fire.ash))
    assert fire.fertility_bonus(sample_ash) >= 0.50


def test_wildfire_scenario_ignites_and_repels_nearby_wildlife() -> None:
    _, sim = build_world(2026, Scenario.WILDFIRE)
    advance_to(sim, round(15.0 / STEP))
    summary = report(sim, 2026)
    assert summary["wildfire"]["ignitions"] >= 1
    assert summary["wildfire"]["active_burning"] >= 1

    # Direct wildlife flight check within Manhattan distance <= 3
    fire_cell = next(iter(sim.wildfire.burning))
    adj = sim.habitat.land[fire_cell].neighbors[0]
    rabbit = sim._add_animal(Species.RABBIT, Sex.FEMALE, adj, adult=True)
    rabbit.next_cell = None
    rabbit.busy = 0.0
    sim.step()
    assert rabbit.action == Action.FLEE
