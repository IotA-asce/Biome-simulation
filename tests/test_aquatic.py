from math import hypot
from statistics import median

from biome_sim.aquatic import MAX_SCHOOL_SIZE, MIN_SPEED, MAX_SPEED, SCATTER_SPEED, AquaticLife
from biome_sim.birds import CoastalBirds
from biome_sim.life import STEP
from biome_sim.terrain.terrain import Terrain, TerrainParams


def test_seeded_schools_feeding_and_spawning_stay_underwater() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=41))
    original, replay = [AquaticLife(terrain, 2026) for _ in range(2)]
    assert original.schools and original.schools == replay.schools
    for tick in range(1200):
        for ecosystem in (original, replay):
            ecosystem.step(STEP, (tick + 1) * STEP, 0.67, 0.59)
        if tick % 40 == 0:
            for school in original.schools:
                assert len(school.fish) <= MAX_SCHOOL_SIZE
                assert 0 <= school.algae <= 1
                for fish in school.fish:
                    assert terrain.surface_height(fish.x, fish.z) < fish.y < 0
                    assert MIN_SPEED - 1e-4 <= fish.speed <= MAX_SPEED + 1e-4
    assert original.schools == replay.schools
    assert original.births == replay.births > 0
    assert original.meals == replay.meals > 0


def test_fish_boids_maintain_spacing_and_alignment_without_clumping() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=41))
    water = AquaticLife(terrain, 2026)
    for tick in range(480):
        water.step(STEP, (tick + 1) * STEP, 0.72, 0.61)

    nearest_distances = []
    alignments = []
    for school in water.schools:
        if len(school.fish) < 4:
            continue
        vx_sum = sum(f.vx for f in school.fish)
        vy_sum = sum(f.vy for f in school.fish)
        vz_sum = sum(f.vz for f in school.fish)
        avg_mag = hypot(vx_sum, vy_sum, vz_sum)
        mean_spd = sum(f.speed for f in school.fish)
        alignments.append(avg_mag / max(1e-6, mean_spd))
        for i, fi in enumerate(school.fish):
            dists = [
                hypot(fi.x - fj.x, fi.y - fj.y, fi.z - fj.z)
                for j, fj in enumerate(school.fish)
                if i != j
            ]
            nearest_distances.append(min(dists))

    assert nearest_distances and median(nearest_distances) >= 1.15
    assert min(nearest_distances) >= 0.45
    assert alignments and sum(alignments) / len(alignments) >= 0.40


def test_fish_boids_scatter_from_diving_bird_threat() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=41))
    calm = AquaticLife(terrain, 2026)
    panicked = AquaticLife(terrain, 2026)
    for tick in range(160):
        t = (tick + 1) * STEP
        calm.step(STEP, t, 0.7, 0.6)
        panicked.step(STEP, t, 0.7, 0.6)

    target_school = panicked.schools[0]
    cx, cy, cz = target_school.center()
    calm_speeds = [f.speed for f in calm.schools[0].fish]
    for _ in range(8):
        panicked.step(STEP, 21.0, 0.7, 0.6, threats=((cx, cy + 0.3, cz),))
    panic_speeds = [f.speed for f in target_school.fish]
    assert panicked.scatters > 0
    assert max(panic_speeds) >= SCATTER_SPEED - 0.5
    assert sum(panic_speeds) / len(panic_speeds) > sum(calm_speeds) / len(calm_speeds)


def test_expired_school_does_not_spawn_from_food_alone() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=41))
    life = AquaticLife(terrain, 18)
    school = life.schools[0]
    count = len(school.fish)
    for fish in school.fish:
        fish.age = fish.lifespan
    school.cooldown = 0
    school.algae = 1
    life.step(STEP, 0, 0.67, 0.59)
    assert not school.fish and life.deaths == count
    assert life.births == 0


def test_thriving_school_disperses_to_recolonize_empty_reef() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=41))
    first = AquaticLife(terrain, 2026)
    replay = AquaticLife(terrain, 2026)
    for ecosystem in (first, replay):
        ecosystem.schools[0].fish.clear()
        donor = ecosystem.schools[1]
        while len(donor.fish) < 15:
            ecosystem._spawn(donor, age=40.0)
        for fish in donor.fish:
            fish.age = 40.0
            fish.hunger = 0.20
        ecosystem._dispersal_cooldown = 0.0
        ecosystem.step(STEP, STEP, 0.72, 0.60)
    assert first.dispersals == replay.dispersals == 2
    assert len(first.schools[0].fish) == 2
    for fish in first.schools[0].fish:
        assert terrain.surface_height(fish.x, fish.z) < fish.y < 0.0
    assert first.schools == replay.schools


def test_birds_respect_sustainable_reef_floor() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=41))
    water = AquaticLife(terrain, 2026)
    coast = CoastalBirds(terrain, water, 2026)
    for school in water.schools:
        school.fish = school.fish[:3]
    bird = coast.colonies[0].birds[0]
    assert coast._prey(bird) is None
    water._spawn(water.schools[1], age=45.0)
    assert len(water.schools[1].fish) == 4
    target = coast._prey(bird)
    assert target is not None and target[0] is water.schools[1]
