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
