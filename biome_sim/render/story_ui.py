"""Narrative status helpers, live Chronicle feed, and Story Director banner."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pygame

from biome_sim.life import Action, Animal, LifeSimulation
from biome_sim.story import EventKind, StoryEvent

if TYPE_CHECKING:
    from biome_sim.director import StoryDirector

_EVENT_COLORS = {
    EventKind.PACK_HUNT: (247, 178, 92),
    EventKind.APEX_HUNT: (242, 134, 98),
    EventKind.FIRST_HUNT: (235, 168, 114),
    EventKind.TERRITORY_CLASH: (238, 112, 112),
    EventKind.WILDFIRE_FLIGHT: (255, 148, 84),
    EventKind.STRAIT_CROSSING: (118, 222, 242),
    EventKind.MATE_BOND: (236, 172, 224),
    EventKind.BIRTH: (172, 228, 148),
    EventKind.CLOSE_ESCAPE: (235, 208, 128),
    EventKind.ELDER_MILESTONE: (212, 218, 232),
    EventKind.PASSING: (182, 188, 198),
}


def describe_intent(sim: LifeSimulation, animal: Animal) -> str:
    action = animal.action
    if action == Action.HUNT:
        return "hunting prey"
    if action == Action.STALK:
        return "stalking through cover"
    if action == Action.FLEE:
        return "fleeing danger"
    if action == Action.FORAGE:
        return "foraging for food"
    if action == Action.EAT:
        return "feeding"
    if action == Action.EAT_CARRION:
        return "scavenging remains"
    if action == Action.SCAVENGE:
        return "seeking carrion"
    if action == Action.DRINK:
        return "heading to water"
    if action == Action.WATER:
        return "drinking at water's edge"
    if action == Action.MATE:
        return "seeking a mate"
    if action == Action.COURT:
        return "courting a partner"
    if action == Action.CALL:
        return "calling across the ridge"
    if action == Action.REST:
        return "resting to recover stamina"
    if action == Action.SEEK_BURROW:
        return "bolting toward a warren"
    if action == Action.BURROW:
        return "sheltering inside a burrow"
    if action == Action.SEEK_NURSERY:
        return "seeking a birth burrow"
    if action == Action.NURSERY:
        return "nursing young in the warren"
    if action == Action.DEN:
        return "returning to a birth den"
    if action == Action.NEST:
        return "tending young at the den"

    if animal.bond_partner_id is not None:
        mate = sim.animals.get(animal.bond_partner_id)
        if mate is not None and mate.name:
            return f"roaming alongside {mate.name}"
    if not animal.adult and animal.mother_id is not None:
        mother = sim.animals.get(animal.mother_id)
        if mother is not None and mother.name:
            return f"following mother {mother.name}"
    return "roaming the terrain"


def _fit_text(font: pygame.font.Font, text: str, max_width: int) -> str:
    if max_width <= 12 or font.size(text)[0] <= max_width:
        return text
    ellipsis = "..."
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if font.size(text[:mid].rstrip() + ellipsis)[0] <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return (text[:lo].rstrip() + ellipsis) if lo > 0 else ellipsis


def story_feed_layout(
    screen_size: tuple[int, int],
    font: pygame.font.Font,
    sim: LifeSimulation,
    toolbar_top: int,
    *,
    max_events: int = 5,
) -> tuple[pygame.Rect, list[tuple[pygame.Rect, StoryEvent]]] | None:
    screen_w, _ = screen_size
    if toolbar_top < 110 or screen_w < 320:
        return None
    card_w = min(470, screen_w - 24)
    line_h = font.get_linesize() + 3
    max_rows_fit = max(1, (toolbar_top - 52) // line_h)
    events = sim.story.recent(min(max_events, max_rows_fit))
    row_count = max(1, len(events))
    card_h = 20 + (1 + row_count) * line_h
    top = max(12, toolbar_top - 10 - card_h)
    rect = pygame.Rect(12, top, card_w, card_h)
    rows = [
        (
            pygame.Rect(16, top + 7 + (idx + 1) * line_h, card_w - 8, line_h),
            ev,
        )
        for idx, ev in enumerate(events)
    ]
    return rect, rows


def story_feed_event_at(
    screen_size: tuple[int, int],
    font: pygame.font.Font,
    sim: LifeSimulation,
    toolbar_top: int,
    point: tuple[int, int],
    *,
    max_events: int = 5,
) -> StoryEvent | None:
    layout = story_feed_layout(
        screen_size, font, sim, toolbar_top, max_events=max_events
    )
    if layout is None:
        return None
    _, rows = layout
    return next((ev for r, ev in rows if r.collidepoint(point)), None)


def draw_story_feed(
    screen: pygame.Surface,
    font: pygame.font.Font,
    sim: LifeSimulation,
    toolbar_top: int,
    *,
    active_actor_id: int | None = None,
    max_events: int = 5,
) -> pygame.Rect | None:
    layout = story_feed_layout(
        screen.get_size(), font, sim, toolbar_top, max_events=max_events
    )
    if layout is None:
        return None
    rect, rows = layout
    card_w = rect.width
    line_h = font.get_linesize() + 3

    panel = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
    pygame.draw.rect(panel, (13, 21, 24, 224), panel.get_rect(), border_radius=7)
    pygame.draw.rect(panel, (62, 86, 84, 230), panel.get_rect(), width=1, border_radius=7)

    header = _fit_text(font, "Island Chronicle · Live Feed  (click row / O)", card_w - 22)
    panel.blit(font.render(header, True, (238, 214, 152)), (11, 8))

    if not rows:
        panel.blit(
            font.render("Observing early wildlife across the island...", True, (176, 194, 190)),
            (11, 8 + line_h),
        )
    else:
        mouse = pygame.mouse.get_pos()
        for idx, (row_rect, ev) in enumerate(rows):
            if row_rect.collidepoint(mouse):
                local_row = pygame.Rect(
                    4, 7 + (idx + 1) * line_h, card_w - 8, line_h
                )
                pygame.draw.rect(panel, (34, 58, 62, 185), local_row, border_radius=4)
            highlighted = active_actor_id is not None and (
                ev.actor_id == active_actor_id or ev.partner_id == active_actor_id
            )
            prefix = "• " if highlighted else ""
            raw = f"{prefix}[{int(ev.time)}s] {ev.summary}"
            line = _fit_text(font, raw, card_w - 22)
            color = _EVENT_COLORS.get(ev.kind, (218, 230, 226))
            panel.blit(font.render(line, True, color), (11, 8 + (idx + 1) * line_h))

    screen.blit(panel, rect.topleft)
    return rect


def draw_story_banner(
    screen: pygame.Surface,
    font: pygame.font.Font,
    director: StoryDirector,
    sim: LifeSimulation,
) -> pygame.Rect | None:
    if not director.active:
        return None
    screen_w, _ = screen.get_size()
    if screen_w < 640:
        return None

    protagonist = (
        sim.animals.get(director.protagonist_id)
        if director.protagonist_id is not None
        else None
    )
    if protagonist is not None:
        title = f"STORY DIRECTOR · {protagonist.name} ({protagonist.clan_name})"
    elif director.passing_hold > 0.0 and director.last_passing_name:
        title = f"STORY DIRECTOR · Remembering {director.last_passing_name}"
    else:
        title = "STORY DIRECTOR · Searching cast"

    if screen_w >= 1180:
        gap_left = 556
        gap_right = screen_w - 418
        gap_w = gap_right - gap_left
        text_str = _fit_text(font, title, gap_w - 24)
        label = font.render(text_str, True, (244, 226, 174))
        box_w = label.get_width() + 24
        box_h = label.get_height() + 12
        rect = pygame.Rect(gap_left + (gap_w - box_w) // 2, 12, box_w, box_h)
    else:
        max_w = min(400, screen_w - 24)
        text_str = _fit_text(font, title, max_w - 22)
        label = font.render(text_str, True, (244, 226, 174))
        box_w = label.get_width() + 24
        box_h = label.get_height() + 12
        rect = pygame.Rect((screen_w - box_w) // 2, 12, box_w, box_h)

    pill = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
    pygame.draw.rect(pill, (20, 32, 34, 234), pill.get_rect(), border_radius=7)
    pygame.draw.rect(pill, (216, 178, 92, 230), pill.get_rect(), width=1, border_radius=7)
    pill.blit(label, (12, 6))
    screen.blit(pill, rect.topleft)
    return rect
