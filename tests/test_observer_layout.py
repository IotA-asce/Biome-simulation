import pygame

from biome_sim.render.observer import control_at, toolbar_layout
from biome_sim.render.overview import map_region


def test_toolbar_wraps_and_the_map_remains_clear_at_narrow_width() -> None:
    window = (365, 520)
    toolbar = toolbar_layout(window)
    assert len({rect.y for _, _, rect in toolbar}) == 3
    viewport = pygame.Rect((0, 0), window)
    for key, _, rect in toolbar:
        assert viewport.contains(rect)
        assert control_at(toolbar, rect.center) == key
    top = toolbar[0][2].top
    map_bounds = map_region(window, max(94, window[1] - top + 43))
    assert map_bounds.bottom + 33 < top
    assert control_at(toolbar, map_bounds.center) is None


def test_history_tabs_are_inside_the_chart_and_cycle_in_display_order() -> None:
    from biome_sim.render.history import HistoryView, history_region, history_tab_at

    chart = history_region((365, 520), 118)
    width = (chart.width - 18) // len(HistoryView)
    for i, view in enumerate(HistoryView):
        point = chart.x + 9 + i * width + 10, chart.y + 14
        assert history_tab_at(chart, point) == view
        assert view.next() == tuple(HistoryView)[(i + 1) % len(HistoryView)]
    assert history_tab_at(chart, chart.center) is None


def test_overview_renders_straits_wolf_territories_hawks_and_wildfire(monkeypatch) -> None:
    from biome_sim.habitat import Ground, Habitat
    from biome_sim.life import LifeSimulation, Sex, Species
    from biome_sim.raptors import Hawk, IslandHawks, RaptorFlight
    from biome_sim.render.overview import Overview
    from biome_sim.terrain.terrain import Terrain, TerrainParams

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.display.init()
    pygame.font.init()
    try:
        terrain = Terrain(TerrainParams(seed=14, grid=33, size=64.0))
        cells = {
            (0, 0): Ground(3.0, 0.1, 0.56, ()),
            (4, 0): Ground(3.0, 0.1, 0.56, ()),
        }
        habitat = Habitat(
            2.2,
            0.0,
            cells,
            frozenset(),
            island_ids={(0, 0): 0, (4, 0): 1},
            strait_links={(0, 0): ((4, 0),), (4, 0): ((0, 0),)},
        )
        sim = LifeSimulation(habitat, 14, populate=False)
        sim.burrows.add((0, 0))
        sim._add_animal(Species.WOLF, Sex.MALE, (0, 0), adult=True)
        sim.wildfire.ignite((4, 0))
        sim.hawks = IslandHawks(None, habitat, 14, populate=False)
        sim.hawks.hawks.append(
            Hawk(1, (2.0, 8.0, 2.0), (1.0, 0.0, 1.0), 0.3, RaptorFlight.SOAR)
        )

        screen = pygame.Surface((1200, 800), pygame.SRCALPHA)
        font = pygame.font.SysFont(None, 19)
        Overview(terrain).draw(screen, font, sim, (0.0, 2.0, 0.0), None, 0.0)
    finally:
        pygame.quit()
