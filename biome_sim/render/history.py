"""Time series for the land, meadow, wetland, and coast."""

from collections.abc import Iterable
from enum import StrEnum
from typing import NamedTuple

import pygame

from biome_sim.life import RULES, CarrotStage, Species
from biome_sim.observations import HISTORY_SECONDS, SAMPLE_SECONDS, Observation
from biome_sim.render.life import (
    BIRD_COLOR,
    CARROT_COLORS,
    FOX_COLOR,
    POOL_COLOR,
    RABBIT_COLOR,
    WATER_COLOR,
    WOLF_COLOR,
)

INK = (223, 235, 228)
MUTED = (163, 189, 182)
LINE = (46, 65, 65)


class HistoryView(StrEnum):
    LAND = "Land"
    MEADOW = "Meadow"
    WETLANDS = "Wetlands"
    COAST = "Coast"
    EVOLUTION = "Genetics"

    def next(self) -> "HistoryView":
        pages = tuple(HistoryView)
        return pages[(pages.index(self) + 1) % len(HistoryView)]


class Series(NamedTuple):
    label: str
    field: str
    color: tuple[int, int, int]
    lower_max: int = 10
    scale: int = 1
    suffix: str = ""


SERIES = {
    HistoryView.LAND: (
        Series("Ripe carrots", "ripe_carrots", CARROT_COLORS[CarrotStage.RIPE]),
        Series(
            "Rabbits", "rabbits", RABBIT_COLOR, RULES[Species.RABBIT].maximum_population
        ),
        Series("Foxes", "foxes", FOX_COLOR, RULES[Species.FOX].maximum_population),
    ),
    HistoryView.MEADOW: (
        Series("Open flowers", "open_flowers", (229, 172, 233)),
        Series("Bees outside", "bees_outside", (246, 199, 105)),
        Series("Bees total", "bees_total", (231, 222, 139)),
    ),
    HistoryView.WETLANDS: (
        Series("Frogs", "frogs", (188, 225, 139)),
        Series("Tadpoles", "tadpoles", (198, 218, 113)),
        Series("Wet pools", "wet_pools", POOL_COLOR, 4),
    ),
    HistoryView.COAST: (
        Series("Coastal fish", "fish", WATER_COLOR),
        Series("Coastal birds", "birds", BIRD_COLOR),
        Series("Nests in use", "occupied_nests", (237, 198, 145), 2),
    ),
    HistoryView.EVOLUTION: (
        Series("Rabbit speed", "rabbit_speed", RABBIT_COLOR, 140, 100, "%"),
        Series("Rabbit coat", "rabbit_coat", (198, 218, 240), 100, 100, "%"),
        Series("Max gen", "max_generation", FOX_COLOR, 6),
    ),
}


def history_region(window: tuple[int, int], bottom: int = 55) -> pygame.Rect:
    width, height = window
    w = min(width - 24, 510)
    h = min(244 if height >= 515 else 168, height - bottom - 12)
    if width < 270 or height < 350 or h < 120:
        return pygame.Rect(0, 0, 0, 0)
    return pygame.Rect(12, height - h - bottom, w, h)


def _tabs(rect: pygame.Rect) -> list[tuple[HistoryView, pygame.Rect]]:
    w = (rect.width - 18) // len(HistoryView)
    return [
        (view, pygame.Rect(rect.x + 9 + i * w, rect.y + 7, w - 4, 21))
        for i, view in enumerate(HistoryView)
    ]


def history_tab_at(rect: pygame.Rect, point: tuple[int, int]) -> HistoryView | None:
    return next((view for view, tab in _tabs(rect) if tab.collidepoint(point)), None)


def draw_history(
    screen: pygame.Surface,
    font: pygame.font.Font,
    history: Iterable[Observation],
    *,
    view: HistoryView = HistoryView.LAND,
    bottom: int = 55,
    sim: object | None = None,
) -> None:
    samples = list(history)
    region = history_region(screen.get_size(), bottom)
    if not samples or not region.width:
        return
    w, h = region.size
    chart = pygame.Surface(region.size, pygame.SRCALPHA)
    pygame.draw.rect(chart, (13, 21, 24, 243), chart.get_rect(), border_radius=7)
    for page, tab in _tabs(chart.get_rect()):
        if page == view:
            pygame.draw.rect(chart, (47, 81, 70), tab, border_radius=5)
        title = font.render(page, True, INK if page == view else MUTED)
        chart.blit(title, title.get_rect(center=tab.center))

    newest = samples[-1]
    first = max(samples[0].second, newest.second - HISTORY_SECONDS)
    last = max(first + SAMPLE_SECONDS, newest.second)
    evolution_footer = view == HistoryView.EVOLUTION and sim is not None and h >= 210
    row_height = (h - (90 if evolution_footer else 57)) // 3
    plot_x, plot_right = min(125, w // 3 + 13), w - 39
    x_positions = [
        round(plot_x + (plot_right - plot_x) * (sample.second - first) / (last - first))
        for sample in samples
    ]
    rain_spans = [
        (
            x_positions[i],
            max(
                1,
                (x_positions[i + 1] if i + 1 < len(samples) else plot_right)
                - x_positions[i],
            ),
        )
        for i, sample in enumerate(samples)
        if sample.rain >= 0.2
    ]
    for idx, (name, field, color, lower_max, scale, suffix) in enumerate(SERIES[view]):
        values = [round(getattr(sample, field) * scale) for sample in samples]
        wolf_vals = (
            [sample.wolves for sample in samples]
            if view == HistoryView.LAND and field == "foxes"
            else None
        )
        maximum = max(lower_max, max(values), max(wolf_vals) if wolf_vals else 0)
        top = 35 + idx * row_height
        base = top + row_height - 8
        for left, width in rain_spans:
            pygame.draw.rect(chart, (30, 60, 72, 255), (left, top, width, base - top))
        for y in (top, base):
            pygame.draw.line(chart, LINE, (plot_x, y), (plot_right, y))
        points = [
            (x, base - (base - top) * value / maximum)
            for x, value in zip(x_positions, values)
        ]
        if wolf_vals is not None:
            wolf_pts = [
                (x, base - (base - top) * wv / maximum)
                for x, wv in zip(x_positions, wolf_vals)
            ]
            if len(wolf_pts) > 1:
                pygame.draw.aalines(chart, WOLF_COLOR, False, wolf_pts)
            pygame.draw.circle(chart, WOLF_COLOR, wolf_pts[-1], 2)
        if len(points) > 1:
            pygame.draw.aalines(chart, color, False, points)
        pygame.draw.circle(chart, color, points[-1], 3)
        chart.blit(font.render(name, True, color), (11, top))
        val_str = (
            f"{values[-1]} / {wolf_vals[-1]}w"
            if wolf_vals is not None
            else f"{values[-1]}{suffix}"
        )
        value = font.render(val_str, True, INK)
        chart.blit(
            value,
            (11, top + 19)
            if row_height >= 45
            else (plot_x - 8 - value.get_width(), base - value.get_height() + 3),
        )
        chart.blit(font.render(str(maximum), True, MUTED), (plot_right + 5, top - 3))
        chart.blit(font.render("0", True, MUTED), (plot_right + 5, base - 10))

    legend = font.render("Rain", True, WATER_COLOR)
    chart.blit(legend, (11, h - 20))
    pygame.draw.line(chart, (54, 100, 116), (49, h - 13), (61, h - 13), 3)
    chart.blit(font.render(_clock(first), True, MUTED), (plot_x, h - 20))
    end = font.render(_clock(newest.second), True, MUTED)
    if newest.second > first:
        chart.blit(end, (plot_right - end.get_width(), h - 20))
    if evolution_footer and sim is not None:
        _draw_genetics_footer(chart, font, sim, w, h)
    screen.blit(chart, region)


def _draw_genetics_footer(
    chart: pygame.Surface, font: pygame.font.Font, sim: object, width: int, height: int
) -> None:
    by_island: dict[int, list] = {}
    for animal in sim.animals.values():
        if animal.species.value == "rabbit":
            by_island.setdefault(sim.habitat.island_of(animal.cell), []).append(animal)
    if len(by_island) >= 2:
        ranked = sorted(by_island.items(), key=lambda item: -len(item[1]))[:2]
        parts = [
            f"Isl {isl}: coat {sum(a.traits.coat for a in grp)/len(grp):.2f} / spd {sum(a.traits.speed for a in grp)/len(grp):.2f}"
            for isl, grp in sorted(ranked)
        ]
        div_text = "Divergence: " + " vs ".join(parts)
    elif len(by_island) == 1:
        isl, grp = next(iter(by_island.items()))
        div_text = (
            f"Isl {isl} rabbits ({len(grp)}): "
            f"coat {sum(a.traits.coat for a in grp)/len(grp):.2f}, "
            f"spd {sum(a.traits.speed for a in grp)/len(grp):.2f}"
        )
    else:
        div_text = "Island divergence: waiting for rabbit colonies"

    if sim.animals:
        hero = max(
            sim.animals.values(),
            key=lambda a: (a.biography.score(), a.biography.offspring, a.age),
        )
        feats = hero.biography.escapes + hero.biography.hunts + hero.biography.crossings
        hname = getattr(hero, "name", "") or f"#{hero.id}"
        hclan = getattr(hero, "clan_name", "") or f"Clan #{hero.lineage_id}"
        clans = len({a.lineage_id for a in sim.animals.values()})
        hero_text = (
            f"Legend: {hname} ({hclan}) · G{hero.generation} · "
            f"{hero.biography.offspring} off, {feats} feats · {clans} clans"
        )
    else:
        hero_text = "Legend: none living"

    while font.size(div_text)[0] > width - 22 and len(div_text) > 12:
        div_text = div_text[:-2] + "…"
    while font.size(hero_text)[0] > width - 22 and len(hero_text) > 12:
        hero_text = hero_text[:-2] + "…"
    chart.blit(font.render(div_text, True, RABBIT_COLOR), (11, height - 56))
    chart.blit(font.render(hero_text, True, INK), (11, height - 38))


def _clock(seconds: int) -> str:
    return f"{seconds // 60:02}:{seconds % 60:02}"
