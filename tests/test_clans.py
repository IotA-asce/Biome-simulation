from biome_sim.habitat import Ground, Habitat
from biome_sim.life import STEP, LifeSimulation, Sex, Species
from biome_sim.replay import advance_to, build_world, format_chronicle, report
from biome_sim.scenario import Scenario


def test_founding_clans_inherit_lineage_and_parent_ids() -> None:
    cells = {(x, 0): Ground(3.0, 0.1, 0.56, ()) for x in range(3)}
    habitat = Habitat(2.2, 0.0, cells, frozenset(), island_ids={(0, 0): 0, (1, 0): 0, (2, 0): 1})
    sim = LifeSimulation(habitat, 2026, populate=False)
    mother = sim._add_animal(Species.WOLF, Sex.FEMALE, (0, 0), adult=True)
    father = sim._add_animal(Species.WOLF, Sex.MALE, (0, 0), adult=True)
    assert mother.lineage_id == mother.id
    assert father.lineage_id == father.id

    sim._mate(mother, father)
    assert mother.mate_id == father.id
    born = sim._birth(mother, 2)
    assert born >= 1
    pups = [a for a in sim.animals.values() if a.mother_id == mother.id]
    assert pups
    for pup in pups:
        assert pup.lineage_id == mother.lineage_id
        assert pup.parent_ids == (mother.id, father.id)
    assert sim.clan_births[mother.lineage_id] == born

    data = report(sim, 2026)
    clans = {c["lineage_id"]: c for c in data["clans"]}
    assert mother.lineage_id in clans
    assert clans[mother.lineage_id]["births"] == born


def test_chronicle_displays_top_clans_after_simulation() -> None:
    _, sim = build_world(2026, Scenario.NATURAL)
    advance_to(sim, round(300.0 / STEP))
    data = report(sim, 2026)
    assert data["clans"]
    text = format_chronicle(data)
    assert "Top Clans:" in text
    assert "Clan #" in text
