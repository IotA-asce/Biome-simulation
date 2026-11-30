from biome_sim.life import STEP
from biome_sim.nutrients import Remains
from biome_sim.replay import build_world


def test_only_natural_fish_losses_can_drift_to_the_shore() -> None:
    terrain, life = build_world(2026)
    water = life.aquatic
    assert water and life.shore.landings
    _, x, z = life.shore.landings[0]
    shoreward = [
        (x + dx, z + dz)
        for dx, dz in ((4, 0), (-4, 0), (0, 4), (0, -4))
        if terrain.surface_height(x + dx, z + dz) < -0.3
    ]
    expired, captured = water.schools[0].fish[:2]
    expired.x, expired.z = shoreward[0]
    expired.age = expired.lifespan
    assert water.catch(water.schools[0], captured)
    water.step(STEP, 1.0, 0.83, 0.55)
    assert water.losses == [expired] and water.deaths == 2 and water.caught == 1

    life.shore.step(1.0, 0.8, water.losses, life.carrion)
    assert not life.carrion.remains
    arrival, fish_id, cell = life.shore.in_transit[0]
    assert fish_id == expired.id and arrival > 1.0 and cell in life.habitat.land
    life.shore.step(arrival, 0.8, [], life.carrion)
    assert life.carrion.fish_arrivals == 1 and not life.shore.in_transit
    assert life.carrion.consume(cell) == Remains.FISH
    assert life.carrion.consume(cell) is None and life.carrion.fish_scavenged == 1
