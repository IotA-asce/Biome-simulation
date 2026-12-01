import pytest

from biome_sim import audit
from biome_sim.habitat import Ground, Habitat
from biome_sim.life import STEP, LifeSimulation, Sex, Species


def test_seed_list_parses_uint32_in_requested_order() -> None:
    assert audit.parse_seeds("7, 2026,-1,7") == [7, 2026, 4294967295, 7]
    with pytest.raises(ValueError):
        audit.parse_seeds("7,,2026")


def test_audit_reports_sampled_losses_peaks_and_terminal_counts(monkeypatch) -> None:
    habitat = Habitat(2.2, 0, {(0, 0): Ground(2, 0.1, 0.52)}, frozenset())

    def world(seed, scenario):
        sim = LifeSimulation(habitat, seed, populate=False, scenario=scenario)
        rabbit = sim._add_animal(Species.RABBIT, Sex.FEMALE, (0, 0), adult=True)
        rabbit.lifespan = rabbit.age + 1.25
        return None, sim

    monkeypatch.setattr(audit, "build_world", world)
    result = audit.compare([7, 21], int(3 / STEP))
    runs = result["runs"]
    assert [run["seed"] for run in runs] == [7, 21]
    assert all(run["initial"]["rabbits"] == 1 for run in runs)
    assert all(run["peaks"]["rabbits"] == 1 for run in runs)
    assert all(run["final"]["rabbits"] == 0 for run in runs)
    assert all(run["first_observed_absence"]["rabbits"] == 2 for run in runs)
    assert all(run["first_observed_absence"]["foxes"] is None for run in runs)
    assert "Rabbits and foxes present in 0 of 2 runs." in audit.comparison_table(result)


def test_main_chronicle_outputs_populations_and_archipelago(capsys) -> None:
    from main import main

    main(["--seed", "2026", "--at", "600", "--chronicle"])
    out = capsys.readouterr().out
    assert "Island Chronicle · Seed 2026 · 600.0s" in out
    assert "Populations:" in out
    assert "Archipelago:" in out
    assert "Genetics:" in out
    assert "Notable Lineages:" in out
