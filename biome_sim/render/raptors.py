"""3D geometry for wild berry bushes and soaring island hawks."""

from math import cos, pi, sin, tau

from biome_sim.berries import BerryField
from biome_sim.raptors import IslandHawks, RaptorFlight
from biome_sim.render.mesh import Instance
from biome_sim.terrain.terrain import Terrain

LEAF_TINT = (0.18, 0.41, 0.17)
BERRY_RIPE = (0.79, 0.12, 0.24)
HAWK_CHESTNUT = (0.42, 0.25, 0.14)
HAWK_DARK = (0.21, 0.14, 0.10)
HAWK_CREAM = (0.83, 0.74, 0.56)
HAWK_BEAK = (0.88, 0.67, 0.18)


def _angle_diff(target: float, current: float) -> float:
    return (target - current + pi) % tau - pi


def draw_berries_and_hawks(
    parts: dict[str, list[Instance]],
    berries: BerryField,
    hawks: IslandHawks | None,
    terrain: Terrain,
    time: float,
    elapsed: float,
    step_dt: float = 0.125,
) -> None:
    for cell, bush in berries.bushes.items():
        x, z = berries.habitat.position(cell)
        y = terrain.surface_height(x, z)
        angle = cell[0] * 1.31 + cell[1] * 2.17
        parts["rock"].append(
            Instance((x, y + 0.27, z), (0.50, 0.34, 0.46), LEAF_TINT, angle)
        )
        for i in range(bush.berries):
            a = angle + i * 1.57
            bx = x + 0.36 * cos(a)
            bz = z + 0.36 * sin(a)
            by = y + 0.28 + (i % 2) * 0.12
            parts["body"].append(
                Instance((bx, by, bz), (0.095, 0.095, 0.095), BERRY_RIPE, a)
            )

    if hawks is None:
        return

    alpha = min(1.0, max(0.0, elapsed / max(1e-6, step_dt)))
    for hawk in hawks.hawks:
        perched = hawk.flight == RaptorFlight.PERCH
        stoop = hawk.flight == RaptorFlight.STOOP
        hx0, hy0, hz0 = hawk.prev_position
        hx1, hy1, hz1 = hawk.position
        x = hx0 + (hx1 - hx0) * alpha
        y = hy0 + (hy1 - hy0) * alpha
        z = hz0 + (hz1 - hz0) * alpha
        y = max(y, terrain.surface_height(x, z) + 0.35)
        yaw = hawk.prev_yaw + _angle_diff(hawk.yaw, hawk.prev_yaw) * alpha
        pitch = hawk.prev_pitch + (hawk.pitch - hawk.prev_pitch) * alpha
        bank = hawk.prev_bank + (hawk.bank - hawk.prev_bank) * alpha
        sy, cy = sin(yaw), cos(yaw)
        sp, cp = sin(pitch), cos(pitch)
        sb, cb = sin(bank), cos(bank)
        size = 1.38
        glide = hawk.glide_blend
        phase = hawk.wing_phase + (alpha - 1.0) * step_dt * 4.5 * (1.0 - 0.80 * glide)
        if not perched:
            y -= size * 0.04 * cos(phase) * (1.0 - glide)

        def part(shape, side, height, forward, scale, color, *, roll=0.0, pitch_off=0.0):
            side, height = cb * side - sb * height, sb * side + cb * height
            height, forward = cp * height + sp * forward, -sp * height + cp * forward
            px = x + size * (side * cy + forward * sy)
            pz = z + size * (-side * sy + forward * cy)
            py = y + size * height
            parts[shape].append(
                Instance(
                    (px, py, pz),
                    tuple(ax * size for ax in scale),
                    color,
                    yaw,
                    pitch + pitch_off,
                    roll=roll + bank,
                )
            )

        part("body", 0, 0, -0.14, (0.20, 0.18, 0.56), HAWK_CHESTNUT)
        part("body", 0, -0.05, 0.08, (0.17, 0.12, 0.35), HAWK_CREAM)
        part("rock", 0, 0.03, -0.64, (0.23, 0.055, 0.30), HAWK_DARK)
        part("body", 0, 0.12, 0.36, (0.14, 0.14, 0.18), HAWK_CHESTNUT)
        part("cone", 0, 0.07, 0.55, (0.065, 0.14, 0.055), HAWK_BEAK, pitch_off=-1.65)
        for side in (-1, 1):
            if perched:
                part("body", side * 0.18, 0.03, -0.14, (0.075, 0.14, 0.44), HAWK_DARK, roll=side * 0.32)
            else:
                flap_amp = (1.0 - glide) * 0.42 + glide * 0.05
                dihedral = 0.11 * glide
                flap = sin(phase) * flap_amp + dihedral
                wing = "wing_left" if side < 0 else "wing_right"
                span = 0.46 if stoop else 1.24
                part(wing, side * 0.16, 0.04, -0.06, (span, 1.0, 1.04), HAWK_CHESTNUT, roll=side * flap)
                part(wing, side * 0.15, 0.02, -0.08, (span * 0.72, 1.0, 0.82), HAWK_CREAM, roll=side * flap)
