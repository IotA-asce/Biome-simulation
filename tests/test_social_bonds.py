from __future__ import annotations

from biome_sim.habitat import Cell, Ground, Habitat
from biome_sim.life import RULES, STEP, Action, LifeSimulation, Sex, Species, Traits
from biome_sim.render.models import life_geometry
from biome_sim.replay import advance_to, build_world
from biome_sim.story import EventKind
from biome_sim.terrain.terrain import Terrain, TerrainParams


def _line_habitat(length: int = 16) -> Habitat:
    cells: dict[Cell, Ground] = {}
    for x in range(length):
        neighbors = tuple(nx for nx in ((x - 1, 0), (x + 1, 0)) if 0 <= nx[0] < length)
        cells[(x, 0)] = Ground(3.5, 0.1, 0.55, neighbors)
    island_ids = {cell: 0 for cell in cells}
    return Habitat(2.2, 0.0, cells, frozenset(), island_ids=island_ids)


def test_elder_fur_silvering_shifts_coat_without_mutating_traits() -> None:
    hab = _line_habitat(4)
    sim = LifeSimulation(hab, 2026, populate=False)
    for species, coat_val in ((Species.WOLF, 0.15), (Species.FOX, 0.65), (Species.RABBIT, 0.10)):
        animal = sim._add_animal(species, Sex.MALE, (1, 0), adult=True)
        animal.traits = Traits(0.5, 0.5, 1.0, 1.0, 1.0, coat=coat_val, size=1.0, vision=1.0)
        animal.age = animal.lifespan * 0.30
        young_body, young_back = animal.coat_color

        animal.age = animal.lifespan * 0.90
        elder_body, elder_back = animal.coat_color

        assert animal.traits.coat == coat_val
        assert sum(elder_body) > sum(young_body)
        assert sum(elder_back) > sum(young_back)


def test_mate_pair_bonding_and_reunion() -> None:
    hab = _line_habitat(18)
    sim = LifeSimulation(hab, 2026, populate=False)
    female = sim._add_animal(Species.FOX, Sex.FEMALE, (2, 0), adult=True)
    male = sim._add_animal(Species.FOX, Sex.MALE, (2, 0), adult=True)
    sim._mate(female, male)

    assert female.bond_partner_id == male.id
    assert male.bond_partner_id == female.id

    female.cell = (2, 0)
    female.previous_cell = None
    female.next_cell = None
    female.busy = 0.0
    female.hunger = 0.1
    female.thirst = 0.1
    female.mate_traits = None
    female.urge = 0.0

    male.cell = (12, 0)
    male.previous_cell = None
    male.next_cell = None
    male.busy = 99.0
    male.hunger = 0.1
    male.thirst = 0.1

    for _ in range(15):
        sim.step()
        if female.cell[0] > 2:
            break
    assert female.cell[0] > 2


def test_juvenile_mother_following() -> None:
    hab = _line_habitat(16)
    sim = LifeSimulation(hab, 2026, populate=False)
    mother = sim._add_animal(Species.WOLF, Sex.FEMALE, (10, 0), adult=True)
    mother.busy = 99.0
    mother.hunger = 0.1
    mother.thirst = 0.1

    pup = sim._add_animal(Species.WOLF, Sex.MALE, (2, 0), adult=False)
    pup.age = RULES[Species.WOLF].adult_age * 0.25
    pup.mother_id = mother.id
    pup.busy = 0.0
    pup.hunger = 0.1
    pup.thirst = 0.1

    for _ in range(15):
        sim.step()
        if pup.cell[0] > 2:
            break
    assert pup.cell[0] > 2


def test_wolf_pack_hunt_shares_kill_and_logs_story_event() -> None:
    hab = _line_habitat(8)
    sim = LifeSimulation(hab, 2026, populate=False)
    killer = sim._add_animal(Species.WOLF, Sex.FEMALE, (3, 0), adult=True, lineage_id=10)
    packmate = sim._add_animal(Species.WOLF, Sex.MALE, (5, 0), adult=True, lineage_id=10)
    prey = sim._add_animal(Species.RABBIT, Sex.FEMALE, (3, 0), adult=True)

    killer.hunger = 0.90
    killer.thirst = 0.0
    killer.weight = 1.00
    packmate.hunger = 0.80
    packmate.thirst = 0.0
    packmate.weight = 1.00
    packmate.busy = 5.0
    prey.busy = 5.0

    sim.step()

    assert prey.id not in sim.animals
    assert packmate.hunger < 0.65
    assert packmate.weight > 1.02
    assert packmate.biography.hunts == 1
    assert any(ev.kind == EventKind.PACK_HUNT for ev in sim.story.events)


def test_rival_wolf_territory_clash_drives_weaker_off() -> None:
    hab = _line_habitat(8)
    sim = LifeSimulation(hab, 2026, populate=False)
    strong = sim._add_animal(Species.WOLF, Sex.MALE, (3, 0), adult=True, lineage_id=1)
    strong.traits = Traits(0.85, 0.5, 1.0, 1.0, 1.0, coat=0.5, size=1.18, vision=1.0)
    weak = sim._add_animal(Species.WOLF, Sex.MALE, (4, 0), adult=True, lineage_id=2)
    weak.traits = Traits(0.25, 0.5, 1.0, 1.0, 1.0, coat=0.5, size=0.84, vision=1.0)
    strong.hunger = 0.1
    strong.thirst = 0.0
    weak.hunger = 0.1
    weak.thirst = 0.0
    weak.stamina = 0.85

    sim.step()

    assert weak.stamina < 0.80
    assert weak.action == Action.FLEE or (weak.next_cell is not None and weak.next_cell[0] > 4)
    assert strong._last_clash_tick > 0
    assert weak._last_clash_tick == strong._last_clash_tick
    assert any(ev.kind == EventKind.TERRITORY_CLASH for ev in sim.story.events)


def test_family_ground_rings_and_none_invariance() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=33, size=64.0))
    hab = _line_habitat(10)
    sim = LifeSimulation(hab, 2026, populate=False)
    sim.focus = None

    mother = sim._add_animal(Species.WOLF, Sex.FEMALE, (2, 0), adult=True)
    protagonist = sim._add_animal(Species.WOLF, Sex.MALE, (4, 0), adult=True)
    mate = sim._add_animal(Species.WOLF, Sex.FEMALE, (6, 0), adult=True)
    pup = sim._add_animal(Species.WOLF, Sex.MALE, (5, 0), adult=False)
    protagonist.mother_id = mother.id
    protagonist.bond_partner_id = mate.id
    pup.mother_id = protagonist.id

    base = life_geometry(sim, terrain, 0.0, underwater=False)
    base_explicit = life_geometry(sim, terrain, 0.0, underwater=False, selected=None)
    assert len(base["body"]) == len(base_explicit["body"])

    with_rings = life_geometry(sim, terrain, 0.0, underwater=False, selected=protagonist.id)
    assert len(with_rings["body"]) - len(base["body"]) == 10 + 3 * 6


def test_social_bonds_determinism_and_600s_sanity() -> None:
    _, a = build_world(2026)
    _, b = build_world(2026)
    advance_to(a, round(60.0 / STEP))
    advance_to(b, round(60.0 / STEP))
    assert a.animals == b.animals
    assert a.stats == b.stats
    assert list(a.story.events) == list(b.story.events)

    advance_to(a, round(600.0 / STEP))
    counts = {sp: sum(1 for x in a.animals.values() if x.species == sp) for sp in Species}
    assert counts[Species.RABBIT] >= 20
    assert counts[Species.FOX] >= 5
    assert counts[Species.WOLF] >= 4
    kinds = {ev.kind for ev in a.story.events}
    assert EventKind.MATE_BOND in kinds
    assert EventKind.PACK_HUNT in kinds or EventKind.TERRITORY_CLASH in kinds
