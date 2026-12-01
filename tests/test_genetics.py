from biome_sim.habitat import Ground, Habitat
from biome_sim.life import STEP, LifeSimulation, Sex, Species, Traits
from biome_sim.replay import advance_to, build_world, report
from biome_sim.scenario import Scenario


def _mini_habitat() -> Habitat:
    land = {
        (x, 0): Ground(3.0, 0.1, 0.56, tuple((n, 0) for n in (x - 1, x + 1) if 0 <= n < 3))
        for x in range(3)
    }
    return Habitat(2.2, 0.0, land, frozenset({(2, 0)}))


def test_quantitative_inheritance_preserves_selected_lineage_traits() -> None:
    sim = LifeSimulation(_mini_habitat(), 42, populate=False)
    fast_parents = (
        Traits(0.5, 0.5, 1.20, 1.15, 0.90, coat=0.90, size=1.18, vision=1.18),
        Traits(0.5, 0.5, 1.18, 1.12, 0.92, coat=0.88, size=1.16, vision=1.20),
    )
    speeds = []
    coats = []
    sizes = []
    for _ in range(30):
        offspring = sim._add_animal(
            Species.RABBIT, Sex.FEMALE, (0, 0), parents=fast_parents, generation=3
        )
        assert offspring.generation == 3
        assert 0.84 <= offspring.traits.speed <= 1.22
        assert 0.82 <= offspring.traits.size <= 1.22
        assert 0.02 <= offspring.traits.coat <= 0.98
        assert 0.80 <= offspring.traits.vision <= 1.25
        speeds.append(offspring.traits.speed)
        coats.append(offspring.traits.coat)
        sizes.append(offspring.traits.size)

    assert sum(speeds) / len(speeds) > 1.14
    assert sum(coats) / len(coats) > 0.80
    assert sum(sizes) / len(sizes) > 1.10


def test_coat_morph_names_and_seasonal_camouflage_tradeoff() -> None:
    sim = LifeSimulation(_mini_habitat(), 9, populate=False)
    frost_rabbit = sim._add_animal(Species.RABBIT, Sex.FEMALE, (0, 0), adult=True)
    frost_rabbit.traits = Traits(0.4, 0.5, 1.0, 1.0, 1.0, coat=0.90, size=1.0, vision=1.0)
    meadow_rabbit = sim._add_animal(Species.RABBIT, Sex.MALE, (1, 0), adult=True)
    meadow_rabbit.traits = Traits(0.4, 0.5, 1.0, 1.0, 1.0, coat=0.42, size=1.0, vision=1.0)
    silver_fox = sim._add_animal(Species.FOX, Sex.FEMALE, (2, 0), adult=True)
    silver_fox.traits = Traits(0.5, 0.5, 1.0, 1.0, 1.0, coat=0.12, size=1.0, vision=1.0)

    assert frost_rabbit.variant_name == "Pale Frost"
    assert meadow_rabbit.variant_name == "Meadow Brown"
    assert silver_fox.variant_name == "Silver Fox"
    assert frost_rabbit.coat_color != meadow_rabbit.coat_color
    assert sim._stealth_offset(frost_rabbit, 0.8) == -1
    assert sim._stealth_offset(meadow_rabbit, 0.8) == 0
    assert sim._stealth_offset(meadow_rabbit, 0.0) == -1


def test_replay_report_tracks_generations_and_variants() -> None:
    _, world = build_world(2026, Scenario.NATURAL)
    advance_to(world, round(300.0 / STEP))
    summary = report(world, 2026)
    gen = summary["genetics"]
    assert gen["rabbit"]["count"] > 0
    assert gen["rabbit"]["max_generation"] >= 2
    assert len(gen["rabbit"]["variants"]) >= 2
    assert world.history[-1].max_generation >= 2


def test_genetics_history_view_renders_island_divergence_and_legend(monkeypatch) -> None:
    import pygame
    from biome_sim.render.history import HistoryView, draw_history

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.display.init()
    pygame.font.init()
    try:
        cells = {
            (0, 0): Ground(3.0, 0.1, 0.56, ()),
            (4, 0): Ground(3.0, 0.1, 0.56, ()),
        }
        habitat = Habitat(2.2, 0.0, cells, frozenset(), island_ids={(0, 0): 0, (4, 0): 1})
        sim = LifeSimulation(habitat, 14, populate=False)
        r0 = sim._add_animal(Species.RABBIT, Sex.FEMALE, (0, 0), adult=True)
        r0.traits = Traits(0.5, 0.5, 1.15, 1.0, 1.0, coat=0.85, size=1.0, vision=1.0)
        r1 = sim._add_animal(Species.RABBIT, Sex.MALE, (4, 0), adult=True)
        r1.traits = Traits(0.5, 0.5, 0.92, 1.0, 1.0, coat=0.22, size=1.0, vision=1.0)
        r0.biography.offspring = 3
        advance_to(sim, round(4.0 / STEP))
        assert sim.history

        screen = pygame.Surface((1200, 800), pygame.SRCALPHA)
        font = pygame.font.SysFont(None, 19)
        draw_history(screen, font, sim.history, view=HistoryView.EVOLUTION, bottom=55, sim=sim)
    finally:
        pygame.quit()
