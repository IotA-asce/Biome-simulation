from biome_sim.habitat import Ground, Habitat
from biome_sim.life import STEP
from biome_sim.pollination import Bloom, Flower, Hive, Pollination


def meadow() -> Pollination:
    land = {
        (x, 0): Ground(
            3, 0.10, 0.57, tuple((i, 0) for i in (x - 1, x + 1) if 0 <= i < 8)
        )
        for x in range(8)
    }
    garden = Pollination(
        Habitat(2.2, 0, land, frozenset()), 7, frozenset(), populate=False
    )
    garden.hives[(0, 0)] = Hive(stores=0, cooldown=100)
    garden.flowers[(2, 0)] = Flower(Bloom.OPEN, 60, 0.95)
    garden.flowers[(4, 0)] = Flower(Bloom.OPEN, 60, 0.95)
    return garden


def advance(
    garden: Pollination, seconds: float, *, rain: float = 0, daylight: float = 0.8
) -> None:
    for _ in range(round(seconds / STEP)):
        garden.step(STEP, 0.58, 0, rain, daylight)


def test_workers_transfer_pollen_between_flowers_and_return_nectar() -> None:
    garden = meadow()
    garden._add_worker((0, 0))
    advance(garden, 5)
    assert garden.transfers >= 1
    assert garden.flowers[(4, 0)].pollinated
    assert garden.hives[(0, 0)].stores > 0.6


def test_rain_and_darkness_send_workers_home() -> None:
    garden = meadow()
    bee = garden._add_worker((0, 0))
    bee.cell = (4, 0)
    advance(garden, 3, rain=0.8)
    assert bee.cell == bee.home and bee.destination is None and garden.transfers == 0
    advance(garden, 3, daylight=0.1)
    assert bee.cell == bee.home and bee.destination is None
    advance(garden, 0.25)
    assert bee.destination == (2, 0)


def test_pollinated_flowers_spread_and_hives_hatch_with_enough_stores() -> None:
    garden = meadow()
    garden.flowers[(2, 0)].pollinated = True
    garden.flowers[(2, 0)].clock = STEP
    hive = garden.hives[(0, 0)]
    hive.cooldown, hive.stores = 0.0, 1.5
    advance(garden, STEP)
    assert len(garden.flowers) == 3 and garden.spread == 1
    assert garden.flowers[(2, 0)].stage == Bloom.SPENT
    assert not garden.workers
    hive.stores = 1.7
    advance(garden, STEP)
    assert len(garden.workers) == garden.hatches == 1
    assert hive.stores < 0.2
