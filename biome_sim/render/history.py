"""Small population charts for the simulation's observer view."""

from collections.abc import Callable, Iterable

import pygame

from biome_sim.life import RULES, CarrotStage, Species
from biome_sim.observations import (
    HISTORY_SECONDS,
    SAMPLE_SECONDS,
    Observation,
)
from biome_sim.render.life import (
    CARROT_COLORS,
    FOX_COLOR,
    RABBIT_COLOR,
    WATER_COLOR,
)

INK = (223, 235, 228)
MUTED = (163, 189, 182)
LINE = (46, 65, 65)


def draw_history(
    screen: pygame.Surface,
    font: pygame.font.Font,
    history: Iterable[Observation],
    *,
    pollinators_and_fish: bool = False,
    bottom: int = 55,
) -> None:
    samples = list(history)
    if not samples or screen.get_height() < 350 or screen.get_width() < 270:
        return
    w = min(screen.get_width() - 24, 510)
    h = min(
        244 if screen.get_height() >= 515 else 168, screen.get_height() - bottom - 12
    )
    if h < 120:
        return
    chart = pygame.Surface((w, h), pygame.SRCALPHA)
    pygame.draw.rect(chart, (13, 21, 24, 243), chart.get_rect(), border_radius=7)
    title = font.render(
        "Pollinators and fish" if pollinators_and_fish else "Ecosystem history",
        True,
        INK,
    )
    hint = font.render(
        "Shift+H switch  ·  H close" if w >= 350 else "H close", True, MUTED
    )
    chart.blit(title, (12, 10))
    chart.blit(hint, (w - hint.get_width() - 12, 10))
    newest = samples[-1]
    first = max(samples[0].second, newest.second - HISTORY_SECONDS)
    last = max(first + SAMPLE_SECONDS, newest.second)
    row_height = (h - 57) // 3
    plot_x, plot_right = min(125, w // 3), w - 39
    rows: tuple[
        tuple[str, Callable[[Observation], int], int, tuple[int, int, int]], ...
    ] = (
        (
            "Ripe carrots",
            lambda sample: sample.ripe_carrots,
            max(10, max(s.ripe_carrots for s in samples)),
            CARROT_COLORS[CarrotStage.RIPE],
        ),
        (
            "Rabbits",
            lambda sample: sample.rabbits,
            RULES[Species.RABBIT].maximum_population,
            RABBIT_COLOR,
        ),
        (
            "Foxes",
            lambda sample: sample.foxes,
            RULES[Species.FOX].maximum_population,
            FOX_COLOR,
        ),
    )
    if pollinators_and_fish:
        rows = (
            (
                "Open flowers",
                lambda sample: sample.open_flowers,
                max(10, max(s.open_flowers for s in samples)),
                (229, 172, 233),
            ),
            (
                "Bees outside",
                lambda sample: sample.bees_outside,
                max(10, max(s.bees_outside for s in samples)),
                (246, 199, 105),
            ),
            (
                "Coastal fish",
                lambda sample: sample.fish,
                max(10, max(s.fish for s in samples)),
                WATER_COLOR,
            ),
        )
    x_positions = [
        round(plot_x + (plot_right - plot_x) * (sample.second - first) / (last - first))
        for sample in samples
    ]
    for idx, (name, metric, maximum, color) in enumerate(rows):
        top = 35 + idx * row_height
        bottom = top + row_height - 8
        for i, sample in enumerate(samples):
            if sample.rain < 0.2:
                continue
            left = x_positions[i]
            right = (
                x_positions[i + 1]
                if i + 1 < len(samples)
                else min(left + 1, plot_right)
            )
            pygame.draw.rect(
                chart,
                (30, 60, 72, 255),
                (left, top, max(1, right - left), bottom - top),
            )
        for y in (top, bottom):
            pygame.draw.line(chart, LINE, (plot_x, y), (plot_right, y))
        points = [
            (x, bottom - (bottom - top) * metric(sample) / maximum)
            for x, sample in zip(x_positions, samples)
        ]
        if len(points) > 1:
            pygame.draw.aalines(chart, color, False, points)
        pygame.draw.circle(chart, color, points[-1], 3)
        chart.blit(font.render(name, True, color), (11, top))
        if row_height >= 45:
            chart.blit(font.render(str(metric(newest)), True, INK), (11, top + 19))
        else:
            value = font.render(str(metric(newest)), True, INK)
            chart.blit(
                value, (plot_x - 8 - value.get_width(), bottom - value.get_height())
            )
        chart.blit(font.render(str(maximum), True, MUTED), (plot_right + 5, top - 3))
        chart.blit(font.render("0", True, MUTED), (plot_right + 5, bottom - 10))
    legend = font.render("Rain", True, WATER_COLOR)
    chart.blit(legend, (11, h - 20))
    pygame.draw.line(chart, (54, 100, 116), (49, h - 13), (61, h - 13), 3)
    chart.blit(font.render(_clock(first), True, MUTED), (plot_x, h - 20))
    end = font.render(_clock(newest.second), True, MUTED)
    if newest.second > first:
        chart.blit(end, (plot_right - end.get_width(), h - 20))
    screen.blit(chart, (12, screen.get_height() - h - bottom))


def _clock(seconds: int) -> str:
    return f"{seconds // 60:02}:{seconds % 60:02}"
