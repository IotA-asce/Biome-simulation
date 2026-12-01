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


def test_bird_flocking_banking_glide_and_recruitment() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=41))
    water = AquaticLife(terrain, 2026)
    coast = CoastalBirds(terrain, water, 2026)
    max_bank = 0.0
    saw_glide = False
    min_pair = 999.0

    for tick in range(960):
        t = (tick + 1) * STEP
        water.step(STEP, t, 0.72, 0.60, threats=coast.diving_positions())
        coast.step(STEP, t, 0.72, 0.05)
        flying = [
            b
            for col in coast.colonies
            for b in col.birds
            if b.flight != Flight.ROOST and b.age >= 16
        ]
        for b in flying:
            max_bank = max(max_bank, abs(b.bank))
            saw_glide = saw_glide or b.gliding
        cruising = [
            b for b in flying if b.flight in (Flight.PATROL, Flight.HUNT)
        ]
        if tick >= 120 and len(cruising) >= 2:
            for i, a in enumerate(cruising):
                for j in range(i + 1, len(cruising)):
                    b = cruising[j]
                    min_pair = min(
                        min_pair,
                        hypot(
                            a.position[0] - b.position[0],
                            a.position[1] - b.position[1],
                            a.position[2] - b.position[2],
                        ),
                    )

    assert max_bank > 0.04
    assert saw_glide
    assert coast.recruits > 0
    assert min_pair > 0.70


def test_stranded_single_sex_colony_disperses_to_mate() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=41))
    water = AquaticLife(terrain, 2026)
    coast = CoastalBirds(terrain, water, 2026)
    assert len(coast.colonies) >= 2
    col_a, col_b = coast.colonies[0], coast.colonies[1]
    col_a.birds = [b for b in col_a.birds if not b.female][:1]
    col_b.birds = [b for b in col_b.birds if b.female][:1]
    for b in col_a.birds + col_b.birds:
        b.age = 40.0
    coast.step(STEP, STEP, 0.7, 0.0)
    assert coast.dispersals >= 1
    assert any(len({b.female for b in c.birds}) == 2 for c in (col_a, col_b))
