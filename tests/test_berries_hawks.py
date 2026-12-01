from biome_sim.berries import BerryField
from biome_sim.life import STEP, LifeSimulation, Sex, Species
from biome_sim.raptors import IslandHawks, RaptorFlight
from biome_sim.replay import advance_to, build_world, report
from biome_sim.scenario import Scenario
from biome_sim.terrain.terrain import Terrain, TerrainParams


def test_berry_bushes_ripen_with_warmth_and_feed_hungry_foxes() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=41))
    _, sim = build_world(2026, Scenario.NATURAL)
    assert sim.berries.bushes
    target_cell = next(iter(sim.berries.bushes))
    sim.berries.bushes[target_cell].berries = 1
    sim.berries.boost_near(target_cell, radius=0)
    assert sim.berries.bushes[target_cell].boosted > 0
    for _ in range(round(30.0 / STEP)):
        sim.berries.step(STEP, 0.85, 0.25, 0.2)
    assert sim.berries.bushes[target_cell].berries >= 2

    # Place a hungry fox directly on a ripe berry bush with no rabbits nearby
    sim.animals = {k: v for k, v in sim.animals.items() if v.species != Species.RABBIT}
    fox = sim._add_animal(Species.FOX, Sex.FEMALE, target_cell, adult=True)
    fox.hunger = 0.72
    fox.thirst = 0.05
    fox.busy = 0.0
    before = sim.berries.eaten
    sim.step()
    assert sim.berries.eaten == before + 1
    assert fox.hunger < 0.55


def test_island_hawks_soar_stoop_and_respect_no_hawks_scenario() -> None:
    _, nat = build_world(2026, Scenario.NATURAL)
    _, no_hawks = build_world(2026, Scenario.NO_HAWKS)
    assert nat.hawks is not None and len(nat.hawks.hawks) >= 1
    assert no_hawks.hawks is not None and len(no_hawks.hawks.hawks) == 0

    advance_to(nat, round(260.0 / STEP))
    summary = report(nat, 2026)
    assert summary["raptors"]["hawks"] >= 1
    assert summary["raptors"]["stoops"] > 0
    for hawk in nat.hawks.hawks:
        x, y, z = hawk.position
        assert y >= nat.hawks.terrain.surface_height(x, z) + 0.30
