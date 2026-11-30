from math import hypot

from biome_sim.aquatic import AquaticLife
from biome_sim.birds import CoastalBirds, Flight
from biome_sim.life import STEP
from biome_sim.terrain.terrain import Terrain, TerrainParams


def test_bird_catches_fish_once_and_feeds_nest() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=41))
    water = AquaticLife(terrain, 2026)
    coast = CoastalBirds(terrain, water, 2026)
    colony = coast.colonies[0]
    bird = colony.birds[0]
    school = water.schools[0]
    fish = school.fish[0]
    before = len(school.fish)
    perch = bird.position
    bird.position = fish.x, fish.y, fish.z
    bird.flight = Flight.DIVE
    bird.prey = fish.id
    bird.pause = 0
    bird.hunger = 0.6
    coast.step(STEP, STEP, 0.7, 0)
    assert bird.carrying and bird.flight == Flight.RETURN
    assert len(school.fish) == before - 1
    assert not water.catch(school, fish)
    assert coast.catches == water.caught == water.deaths == 1

    bird.position = perch
    bird.velocity = 0.0, 0.0, 0.0
    colony.provisions = 0.3
    colony.nest_cooldown = 0
    coast.step(STEP, 2 * STEP, 0.7, 0)
    assert not bird.carrying and bird.flight == Flight.ROOST
    assert coast.deliveries == coast.hatches == 1
    assert colony.birds[-1].age == 0
    assert bird.hunger < 0.1

    bird.age = bird.lifespan
    coast.step(STEP, 3 * STEP, 0.7, 0)
    assert bird not in colony.birds and coast.deaths == 1


def test_coastal_replay_keeps_flight_above_seabed() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=41))
    reefs = [AquaticLife(terrain, 2026) for _ in range(2)]
    coasts = [CoastalBirds(terrain, reef, 2026) for reef in reefs]
    assert coasts[0].colonies == coasts[1].colonies
    for tick in range(800):
        time = (tick + 1) * STEP
        for reef, coast in zip(reefs, coasts):
            reef.step(STEP, time, 0.7, 0.6)
            coast.step(STEP, time, 0.7, 0.1)
        if tick % 13 == 0:
            for colony in coasts[0].colonies:
                for bird in colony.birds:
                    x, y, z = bird.position
                    assert terrain.surface_height(x, z) < y
                    assert hypot(bird.velocity[0], bird.velocity[2]) <= 6.6 + 1e-8
    assert coasts[0].colonies == coasts[1].colonies
    caught, delivered = coasts[0].catches, coasts[0].deliveries
    carried = sum(
        bird.carrying for colony in coasts[0].colonies for bird in colony.birds
    )
    assert delivered > 0 and caught == delivered + carried
    assert (coasts[1].catches, coasts[1].deliveries) == (caught, delivered)
