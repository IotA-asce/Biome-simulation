"""3D geometry for flowering meadows and pollinator flight."""

from math import atan2, cos, hypot, pi, sin, tau

from biome_sim.pollination import WORKER_SPEED, Bloom, Pollination
from biome_sim.render.mesh import Instance
from biome_sim.terrain.terrain import Terrain
from biome_sim.weather import daylight


PETALS = (
    (0.71, 0.33, 0.61),
    (0.43, 0.42, 0.83),
    (0.91, 0.72, 0.32),
    (0.86, 0.79, 0.67),
)


def draw_meadow_models(
    parts: dict[str, list[Instance]],
    state: Pollination,
    terrain: Terrain,
    time: float,
    elapsed: float,
) -> None:
    for cell, flower in state.flowers.items():
        if flower.stage == Bloom.SPENT:
            continue
        x, z = state.habitat.position(cell)
        y = terrain.surface_height(x, z)
        angle = cell[0] * 1.72 + cell[1] * 0.99
        stem_height = 0.49 if flower.stage == Bloom.OPEN else 0.29
        parts["cone"].append(
            Instance(
                (x, y + stem_height * 0.47, z),
                (0.034, stem_height * 0.53, 0.032),
                (0.27, 0.46, 0.17),
                angle,
                0.10,
            )
        )
        if flower.stage == Bloom.BUD:
            parts["rock"].append(
                Instance(
                    (x, y + stem_height, z),
                    (0.082, 0.097, 0.084),
                    (0.31, 0.53, 0.22),
                    angle,
                )
            )
            continue
        petals = PETALS[(cell[0] * 11 + cell[1]) % len(PETALS)]
        for i in range(5):
            a = angle + tau * i / 5
            parts["rock"].append(
                Instance(
                    (x + 0.135 * sin(a), y + stem_height, z + 0.135 * cos(a)),
                    (0.073, 0.046, 0.102),
                    petals,
                    a,
                    0.09,
                )
            )
        parts["rock"].append(
            Instance(
                (x, y + stem_height + 0.024, z),
                (0.086, 0.063, 0.085),
                (0.95, 0.64, 0.19),
                angle,
            )
        )

    for cell in sorted(state.hives):
        x, z = state.habitat.position(cell)
        y = terrain.surface_height(x, z)
        yaw = cell[0] * 0.72 + cell[1] * 0.17
        parts["cone"].append(
            Instance((x, y + 0.38, z), (0.14, 0.42, 0.14), (0.31, 0.22, 0.13), yaw)
        )
        for tier, radius in enumerate((0.32, 0.46, 0.48, 0.37, 0.24)):
            color = (0.57 + tier * 0.045, 0.39 + tier * 0.051, 0.16 + tier * 0.017)
            parts["rock"].append(
                Instance(
                    (x, y + 0.46 + 0.135 * tier, z),
                    (radius, 0.117, radius * 0.88),
                    color,
                    yaw,
                )
            )
        parts["body"].append(
            Instance(
                (x + 0.37 * sin(yaw), y + 0.63, z + 0.37 * cos(yaw)),
                (0.12, 0.095, 0.11),
                (0.12, 0.075, 0.039),
                yaw,
            )
        )

    for bee in state.workers.values():
        if bee.cell == bee.home and bee.destination is None:
            continue
        x, z = state.habitat.position(bee.cell)
        height = 0.72 if bee.cell != bee.home else 0.89
        y = terrain.surface_height(x, z) + height
        yaw = bee.id * 2.4
        if bee.destination is not None:
            nx, nz = state.habitat.position(bee.destination)
            yaw = atan2(nx - x, nz - z)
            progress = min(
                1.0, bee.progress + elapsed * WORKER_SPEED / hypot(nx - x, nz - z)
            )
            y1 = terrain.surface_height(nx, nz) + (
                0.89 if bee.destination == bee.home else 0.72
            )
            x += (nx - x) * progress
            z += (nz - z) * progress
            y += (y1 - y) * progress + 1.75 * sin(pi * progress)
            y = max(y, terrain.surface_height(x, z) + 0.53)
        sy, cy = sin(yaw), cos(yaw)
        parts.setdefault("fish_body", []).append(
            Instance((x, y, z), (0.10, 0.095, 0.19), (0.96, 0.67, 0.17), yaw)
        )
        parts.setdefault("rock", []).append(
            Instance(
                (x - 0.042 * sy, y, z - 0.042 * cy),
                (0.110, 0.098, 0.052),
                (0.105, 0.083, 0.060),
                yaw,
            )
        )
        parts.setdefault("body", []).append(
            Instance(
                (x + 0.15 * sy, y + 0.008, z + 0.15 * cy),
                (0.082, 0.080, 0.078),
                (0.19, 0.143, 0.080),
                yaw,
            )
        )
        if bee.destination is not None:
            flap = 0.55 * sin(91 * time + 2.3 * bee.id)
            parts.setdefault("wing_outer_left", []).append(
                Instance(
                    (x - 0.05 * cy + 0.06 * sy, y + 0.075, z + 0.05 * sy + 0.06 * cy),
                    (0.24, 1.0, 0.22),
                    (0.83, 0.94, 0.95),
                    yaw,
                    roll=-flap,
                )
            )
            parts.setdefault("wing_outer_right", []).append(
                Instance(
                    (x + 0.05 * cy + 0.06 * sy, y + 0.075, z - 0.05 * sy + 0.06 * cy),
                    (0.24, 1.0, 0.22),
                    (0.83, 0.94, 0.95),
                    yaw,
                    roll=flap,
                )
            )
    _draw_butterflies(parts, state, terrain, time)


def _draw_butterflies(
    parts: dict[str, list[Instance]],
    state: Pollination,
    terrain: Terrain,
    time: float,
) -> None:
    if daylight(time) <= 0.52:
        return
    blooms = [cell for cell, flower in state.flowers.items() if flower.stage == Bloom.OPEN]
    if not blooms:
        return
    stride = max(1, len(blooms) // 14)
    selected = sorted(blooms)[::stride][:14]
    wing_colors = ((0.92, 0.49, 0.14), (0.94, 0.88, 0.36))
    for i, cell in enumerate(selected):
        cx, cz = state.habitat.position(cell)
        phase = time * 0.95 + i * 1.7
        x = cx + 0.85 * sin(phase)
        z = cz + 0.65 * sin(phase * 2.0 + 0.6)
        yaw = atan2(0.85 * cos(phase), 1.30 * cos(phase * 2.0 + 0.6))
        y = terrain.surface_height(x, z) + 0.72 + 0.32 * sin(time * 1.8 + i)
        flap = 0.68 * sin(time * 16.0 + i * 2.1)
        color = wing_colors[i % len(wing_colors)]
        parts["body"].append(
            Instance((x, y, z), (0.028, 0.024, 0.078), (0.14, 0.11, 0.09), yaw)
        )
        parts["wing_left"].append(
            Instance((x, y + 0.01, z), (0.14, 0.28, 0.17), color, yaw, roll=-flap)
        )
        parts["wing_right"].append(
            Instance((x, y + 0.01, z), (0.14, 0.28, 0.17), color, yaw, roll=flap)
        )
