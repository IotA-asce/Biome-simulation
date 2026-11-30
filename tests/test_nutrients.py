import pytest

from biome_sim.habitat import Ground, Habitat
from biome_sim.life import (
    STEP,
    Action,
    CarrotPatch,
    CarrotStage,
    Death,
    LifeSimulation,
    Sex,
    Species,
)
from biome_sim.nutrients import CarrionCycle


def soil() -> Habitat:
    return Habitat(
        2.2,
        0,
        {
            (0, 0): Ground(3, 0.11, 0.54, ((1, 0),)),
            (1, 0): Ground(3, 0.11, 0.54, ((0, 0),)),
        },
        frozenset(),
    )


def test_wet_warm_soil_decomposes_carrion_and_accelerates_carrot_growth() -> None:
    hot, cold = CarrionCycle(soil()), CarrionCycle(soil())
    for cycle in (hot, cold):
        cycle.leave_remains((0, 0))
    for _ in range(224):
        hot.step(STEP, 0.9, 0.8, {(1, 0)})
        cold.step(STEP, 0.27, 0, {(1, 0)})
    assert hot.decomposed == 1 and not hot.remains
    assert cold.decomposed == 0 and cold.remains
    assert hot.fertility[(1, 0)] > 0 and (0, 0) not in hot.fertility

    enriched, regular = (
        CarrotPatch(CarrotStage.GROWING),
        CarrotPatch(CarrotStage.GROWING),
    )
    enriched.advance(0.55, 0.7, hot.fertility[(1, 0)])
    regular.advance(0.55, 0.7)
    assert enriched.progress > regular.progress


def test_aboveground_death_provides_one_scavenged_serving() -> None:
    sim = LifeSimulation(soil(), 21, populate=False)
    rabbit = sim._add_animal(Species.RABBIT, Sex.FEMALE, (0, 0), adult=True)
    rabbit.lifespan = rabbit.age + STEP
    foxes = [sim._add_animal(Species.FOX, sex, (0, 0), adult=True) for sex in Sex]
    for fox in foxes:
        fox.hunger, fox.thirst, fox.urge, fox.weight = 0.62, 0.1, 0, 1.0
    sim.step()
    assert sim.stats.deaths[Species.RABBIT, Death.AGE] == 1
    assert sim.carrion.scavenged == 1 and not sim.carrion.remains
    assert foxes[0].action == Action.EAT_CARRION
    assert foxes[0].hunger == pytest.approx(0.30, abs=0.005)
    assert foxes[0].weight > 1.08 and foxes[1].hunger >= 0.62


def test_a_rabbit_that_dies_underground_leaves_no_exposed_carrion() -> None:
    sim = LifeSimulation(soil(), 21, populate=False)
    rabbit = sim._add_animal(Species.RABBIT, Sex.FEMALE, (0, 0), adult=True)
    rabbit.shelter_time, rabbit.lifespan = 3, rabbit.age + STEP
    sim.step()
    assert rabbit.id not in sim.animals
    assert not sim.carrion.remains
