from biome_sim.habitat import Ground, Habitat
from biome_sim.life import STEP, Action, Death, LifeSimulation, Sex, Species, Traits
from biome_sim.replay import advance_to, build_world, report
from biome_sim.scenario import Scenario


def _line_habitat(length: int = 5) -> Habitat:
    land = {
        (x, 0): Ground(3.0, 0.1, 0.56, tuple((n, 0) for n in (x - 1, x + 1) if 0 <= n < length))
        for x in range(length)
    }
    return Habitat(2.2, 0.0, land, frozenset({(length - 1, 0)}))


def test_wolves_hunt_leave_carrion_and_displace_nearby_foxes() -> None:
    sim = LifeSimulation(_line_habitat(), 42, populate=False)
    wolf = sim._add_animal(Species.WOLF, Sex.MALE, (0, 0), adult=True)
    wolf.traits = Traits(0.7, 0.6, 1.0, 1.0, 1.0, coat=0.18, size=1.1, vision=1.1)
    assert wolf.variant_name == "Black Timber"

    fox = sim._add_animal(Species.FOX, Sex.FEMALE, (1, 0), adult=True)
    fox.hunger = 0.25
    fox.thirst = 0.10
    wolf.hunger = 0.86
    wolf.busy = 0.5
    wolf.action = Action.HUNT
    sim.step()
    assert fox.action == Action.FLEE

    rabbit = sim._add_animal(Species.RABBIT, Sex.FEMALE, (0, 0), adult=True)
    wolf.hunger = 0.86
    wolf.thirst = 0.10
    wolf.busy = 0.0
    wolf.next_cell = None
    wolf.progress = 0.0
    sim.step()
    assert rabbit.id not in sim.animals
    assert sim.stats.deaths[Species.RABBIT, Death.PREDATION] == 1
    assert sim.carrion.remains.get((0, 0))


def test_no_wolves_scenario_removes_apex_pack_while_preserving_seed() -> None:
    _, nat = build_world(2026, Scenario.NATURAL)
    _, no_wolves = build_world(2026, Scenario.NO_WOLVES)
    assert any(a.species == Species.WOLF for a in nat.animals.values())
    assert not any(a.species == Species.WOLF for a in no_wolves.animals.values())
    advance_to(nat, round(180.0 / STEP))
    summary = report(nat, 2026)
    assert summary["animals"]["wolf"]["living"] >= 1


def test_fisherian_sex_ratio_and_wolf_prey_conservation() -> None:
    from collections import Counter

    sim = LifeSimulation(_line_habitat(), 2026, populate=False)
    mother = sim._add_animal(Species.WOLF, Sex.FEMALE, (0, 0), adult=True)
    for _ in range(4):
        sim._add_animal(Species.WOLF, Sex.FEMALE, (1, 0), adult=True)
    # 5 females, 0 males -> male_prob should reach upper clamp (0.80)
    sons = 0
    for i in range(200):
        mother.mate_traits = mother.traits
        mother.cell = (0, 0)
        sim.rng.random = lambda: 0.79  # noqa: B023
        before = set(sim.animals)
        sim._birth(mother, 5)
        for aid in list(sim.animals):
            if aid not in before:
                if sim.animals[aid].sex == Sex.MALE:
                    sons += 1
                del sim.animals[aid]
    assert sons / 200 > 0.65

    sim2 = LifeSimulation(_line_habitat(), 7, populate=False)
    w = sim2._add_animal(Species.WOLF, Sex.MALE, (0, 0), adult=True)
    r = sim2._add_animal(Species.RABBIT, Sex.FEMALE, (0, 0), adult=True)
    w.hunger = 0.60
    assert (
        sim2._catchable_prey(w, {(0, 0): [w, r]}, Counter({Species.RABBIT: 10, Species.WOLF: 1}))
        is None
    )


def test_full_world_critical_rabbit_conservation_and_fox_floor() -> None:
    from collections import Counter

    cells = {
        (x, z): Ground(3.0, 0.1, 0.56, ((1, 0),) if x == 0 and z == 0 else ((0, 0),))
        for x in range(20)
        for z in range(20)
    }
    full_habitat = Habitat(2.2, 0.0, cells, frozenset({(19, 19)}))
    sim = LifeSimulation(full_habitat, 2026, populate=False)
    wolf = sim._add_animal(Species.WOLF, Sex.MALE, (0, 0), adult=True)
    rabbit = sim._add_animal(Species.RABBIT, Sex.FEMALE, (0, 0), adult=True)
    fox = sim._add_animal(Species.FOX, Sex.FEMALE, (0, 0), adult=True)
    wolf.hunger = 0.90

    pop_low = Counter({Species.RABBIT: 10, Species.FOX: 18, Species.WOLF: 1})
    assert sim._catchable_prey(wolf, {(0, 0): [wolf, rabbit]}, pop_low) is None
    assert sim._catchable_prey(wolf, {(0, 0): [wolf, fox]}, pop_low) is None

    pop_ok = Counter({Species.RABBIT: 15, Species.FOX: 18, Species.WOLF: 1})
    assert sim._catchable_prey(wolf, {(0, 0): [wolf, rabbit]}, pop_ok) is rabbit
