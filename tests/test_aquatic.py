from biome_sim.aquatic import MAX_SCHOOL_SIZE, AquaticLife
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
    assert original.schools == replay.schools
    assert original.births == replay.births > 0
    assert original.meals == replay.meals > 0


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
