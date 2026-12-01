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
    wolf.hunger = 0.78
    wolf.busy = 0.5
    wolf.action = Action.HUNT
    sim.step()
    assert fox.action == Action.FLEE

    rabbit = sim._add_animal(Species.RABBIT, Sex.FEMALE, (0, 0), adult=True)
    wolf.hunger = 0.78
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
