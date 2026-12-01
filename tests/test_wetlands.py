from biome_sim.habitat import Ground, Habitat
from biome_sim.life import STEP
from biome_sim.rainwater import Basin, RainPools
from biome_sim.wetlands import MAX_FROGS, BroodStage, WetlandFrogs


def make_colony() -> tuple[Basin, WetlandFrogs]:
    cell = (0, 0)
    habitat = Habitat(2.2, 0.0, {cell: Ground(2.5, 0.1, 0.43)}, frozenset())
    pools = RainPools(habitat, None)
    basin = Basin(2.5, 0.31, (), fill=0.87)
    pools.basins[cell] = basin
    return basin, WetlandFrogs(habitat, pools, 93)


def test_frogs_feed_and_an_aquatic_brood_matures_into_froglets() -> None:
    _, first = make_colony()
    _, second = make_colony()
    for _ in range(round(94 / STEP)):
        for life in (first, second):
            life.step(STEP, 0.66, 0.1, 0.43)
    assert first.sites == second.sites
    assert first.meals == second.meals > 0
    assert first.hatched == first.metamorphosed and first.hatched >= 3
    site = first.sites[(0, 0)]
    assert len(site.frogs) == 4 + first.metamorphosed <= MAX_FROGS
    assert any(frog.age < 45 for frog in site.frogs)


def test_dry_pool_loses_tadpoles_and_frogs_wait_in_shelter() -> None:
    basin, life = make_colony()
    site = life.sites[(0, 0)]
    for _ in range(round(39 / STEP)):
        life.step(STEP, 0.66, 0.1, 0.43)
    assert site.brood is not None and site.brood.stage == BroodStage.TADPOLES
    count = site.brood.size
    basin.fill = 0
    for _ in range(round(9 / STEP)):
        life.step(STEP, 0.76, 0.0, 0.6)
    assert site.brood is None and life.dried == count and not life.metamorphosed
    assert len(site.frogs) == 4 and all(frog.sheltered for frog in site.frogs)


def test_frog_can_reach_a_colony_missing_a_mate_over_connected_ground() -> None:
    land = {
        (x, 0): Ground(
            2.5, 0.1, 0.43, tuple((n, 0) for n in (x - 1, x + 1) if 0 <= n < 5)
        )
        for x in range(5)
    }
    habitat = Habitat(2.2, 0.0, land, frozenset())
    pools = RainPools(habitat, None)
    origin, destination = (0, 0), (4, 0)
    for cell in (origin, destination):
        pools.basins[cell] = Basin(2.5, 0.31, (), fill=0.87)
    life = WetlandFrogs(habitat, pools, 93)
    home, far = life.sites[origin], life.sites[destination]
    far.frogs = [frog for frog in far.frogs if frog.female]
    life._add(home, False, age=48)
    for frog in home.frogs:
        frog.rest = 130
        frog.hunger = 0.10
    for _ in range(round(45 / STEP)):
        life.step(STEP, 0.2, 0.7, 0.25)
    assert life.arrivals == 1
    assert len(home.frogs) == 4 and len(far.frogs) == 3
    assert life.living == 7 and any(not frog.female for frog in far.frogs)


def test_every_seed_has_minimum_basins_and_frogs() -> None:
    from biome_sim.replay import build_world

    for seed in (5, 11, 12, 2026):
        _, sim = build_world(seed)
        assert len(sim.pools.basins) >= 2
        assert sim.wetlands.living >= 8


def test_fisherian_sex_balance_biases_skewed_wetland() -> None:
    basin, life = make_colony()
    site = life.sites[(0, 0)]
    site.frogs = [frog for frog in site.frogs if frog.female]  # 2 females, 0 males
    site.brood = None
    from biome_sim.wetlands import Brood

    site.brood = Brood(size=8, stage=BroodStage.TADPOLES, progress=24.0)
    life._brood(site, STEP, basin.fill, 0.7)
    new_males = sum(1 for f in site.frogs if not f.female)
    assert new_males >= 3
