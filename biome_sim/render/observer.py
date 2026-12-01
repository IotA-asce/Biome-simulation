"""Mouse-accessible controls for the native observer view."""

from __future__ import annotations

import pygame

CONTROL_HEIGHT = 29
CONTROL_GAP = 5
EDGE = 12
CONTROLS = (
    (pygame.K_SPACE, "Pause", 59),
    (pygame.K_1, "1×", 36),
    (pygame.K_2, "4×", 36),
    (pygame.K_3, "12×", 43),
    (pygame.K_f, "Follow", 60),
    (pygame.K_t, "Story", 52),
    (pygame.K_m, "Map", 46),
    (pygame.K_h, "History", 62),
    (pygame.K_b, "Hives", 52),
    (pygame.K_j, "Dive", 46),
    (pygame.K_k, "Birds", 51),
    (pygame.K_l, "Pools", 50),
    (pygame.K_i, "Stats", 50),
    (pygame.K_SLASH, "?", 32),
)
GUIDE = (
    ("Click animal / Tab", "Inspect wildlife"),
    ("Drag / arrows / wheel", "Orbit and zoom"),
    ("W A S D / Home", "Pan / return to overview"),
    ("Space / .", "Play or pause / step once"),
    ("1 / 2 / 3", "Set 1× / 4× / 12× speed"),
    ("F / B / J / K / L", "Follow / hives / dive / birds / pools"),
    ("T / Y / O", "Story Director / next cast / story feed"),
    ("Click Chronicle row", "Jump camera to event character"),
    ("E / F12", "Cinema mode (hide HUD) / save screenshot"),
    ("Q / F9", "Tour landmarks / export chronicle"),
    ("X / C / Z", "Wolves / hawks / notable lineage"),
    ("M / H / Shift+H", "Map / history / switch chart"),
    ("I / ?", "Show or hide stats / controls"),
    ("N / F5 / R", "Mute / save replay / regenerate"),
    ("V / U / G / P", "Vegetation / water / wireframe / render scale"),
)


def toolbar_layout(window: tuple[int, int]) -> list[tuple[int, str, pygame.Rect]]:
    width, height = window
    rows: list[list[tuple[int, str, int, int]]] = [[]]
    x = EDGE
    for key, label, size in CONTROLS:
        if x + size > width - EDGE and rows[-1]:
            rows.append([])
            x = EDGE
        rows[-1].append((key, label, size, x))
        x += size + CONTROL_GAP
    top = height - EDGE - len(rows) * (CONTROL_HEIGHT + CONTROL_GAP) + CONTROL_GAP
    return [
        (
            key,
            label,
            pygame.Rect(
                x, top + i * (CONTROL_HEIGHT + CONTROL_GAP), size, CONTROL_HEIGHT
            ),
        )
        for i, row in enumerate(rows)
        for key, label, size, x in row
    ]


def control_at(
    controls: list[tuple[int, str, pygame.Rect]], point: tuple[int, int]
) -> int | None:
    return next((key for key, _, rect in controls if rect.collidepoint(point)), None)


def draw_toolbar(
    screen: pygame.Surface,
    font: pygame.font.Font,
    controls: list[tuple[int, str, pygame.Rect]],
    active: set[int],
    *,
    paused: bool,
) -> None:
    mouse = pygame.mouse.get_pos()
    for key, label, rect in controls:
        if key == pygame.K_SPACE and paused:
            label = "Play"
        highlighted = key in active
        fill = (38, 68, 58, 249) if highlighted else (15, 25, 30, 239)
        outline = (115, 161, 118) if highlighted else (55, 80, 82)
        if rect.collidepoint(mouse):
            outline = (189, 220, 185)
        pygame.draw.rect(screen, fill, rect, border_radius=6)
        pygame.draw.rect(screen, outline, rect, width=1, border_radius=6)
        text = font.render(label, True, (224, 238, 226))
        screen.blit(text, text.get_rect(center=rect.center))


def guide_region(window: tuple[int, int], toolbar_top: int) -> pygame.Rect:
    width, height = window
    rows = len(GUIDE)
    line_height = 21 if width >= 432 else 35
    card_height = min(toolbar_top - 22, 39 + line_height * rows)
    return pygame.Rect(
        EDGE,
        max(EDGE, toolbar_top - card_height - 10),
        max(0, min(451, width - EDGE * 2)),
        max(0, min(height, card_height)),
    )


def guide_row_limit(rect: pygame.Rect) -> int:
    step = 35 if rect.width < 408 else 21
    available = max(0, (rect.height - 32) // step)
    return len(GUIDE) if available >= len(GUIDE) else max(1, (rect.height - 52) // step)


def draw_guide(
    screen: pygame.Surface, font: pygame.font.Font, toolbar_top: int, offset: int = 0
) -> None:
    rect = guide_region(screen.get_size(), toolbar_top)
    if rect.height < 45 or rect.width < 75:
        return
    pygame.draw.rect(screen, (13, 21, 24, 249), rect, border_radius=7)
    pygame.draw.rect(screen, (65, 90, 85), rect, width=1, border_radius=7)
    label = font.render("Observer controls", True, (234, 241, 229))
    screen.blit(label, (rect.x + EDGE, rect.y + 9))
    compact = rect.width < 408
    step = 35 if compact else 21
    y = rect.y + 31
    capacity = guide_row_limit(rect)
    offset = min(offset, max(0, len(GUIDE) - capacity))
    for shortcut, action in GUIDE[offset : offset + capacity]:
        keys = font.render(shortcut, True, (192, 227, 169))
        description = font.render(action, True, (224, 235, 230))
        screen.blit(keys, (rect.x + EDGE, y))
        screen.blit(
            description,
            (rect.x + (EDGE if compact else 164), y + (16 if compact else 0)),
        )
        y += step
    if capacity < len(GUIDE):
        hint = font.render("Scroll or use Page Up / Page Down", True, (167, 193, 182))
        screen.blit(hint, (rect.x + EDGE, rect.bottom - 18))
