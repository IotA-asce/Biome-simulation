"""Render the life around rain pools in world space."""

from math import atan2, cos, pi, sin

from biome_sim.render.mesh import Instance
from biome_sim.terrain.terrain import Terrain
from biome_sim.wetlands import BroodStage, Frog, WetlandFrogs


def draw_frogs(
    parts: dict[str, list[Instance]],
    wetlands: WetlandFrogs,
    terrain: Terrain,
    time: float,
    elapsed: float,
) -> None:
    if wetlands.migration is not None:
        _frog(parts, wetlands.migration.frog, terrain, elapsed)
    for cell, site in wetlands.sites.items():
        basin = wetlands.pools.basins[cell]
        for frog in site.frogs:
            if not frog.sheltered:
                _frog(parts, frog, terrain, elapsed)
        x, z = site.center
        for i in range(int(site.insects)):
            angle = time * (1.1 + 0.14 * (i % 3)) + i * 2.39996
            radius = 0.47 + (i % 5) * 0.35
            px, pz = x + radius * cos(angle), z + radius * sin(angle)
            y = terrain.surface_height(px, pz) + 0.32 + 0.13 * sin(time * 3 + i)
            parts["rock"].append(
                Instance((px, y, pz), (0.033, 0.023, 0.045), (0.52, 0.49, 0.29), angle)
            )
        if site.brood is None or basin.fill < 0.10:
            continue
        eggs = site.brood.stage == BroodStage.EGGS
        y = basin.water_surface + 0.018
        for i in range(site.brood.size):
            angle = i * 2.4 + (0 if eggs else time * (0.66 + i * 0.13))
            radius = (0.09 + 0.045 * i) if eggs else (0.15 + 0.07 * i)
            px, pz = x + radius * cos(angle), z + radius * sin(angle)
            if terrain.surface_height(px, pz) >= y:
                continue
            if eggs:
                parts["rock"].append(
                    Instance((px, y, pz), (0.047, 0.028, 0.047), (0.81, 0.78, 0.63))
                )
            else:
                yaw = atan2(-sin(angle), cos(angle))
                parts["rock"].append(
                    Instance(
                        (px, y, pz), (0.046, 0.029, 0.08), (0.105, 0.15, 0.12), yaw
                    )
                )
                tail = yaw + 0.31 * sin(time * 10 + i)
                tx, tz = px - 0.09 * sin(tail), pz - 0.09 * cos(tail)
                parts["rock"].append(
                    Instance(
                        (tx, y, tz), (0.022, 0.013, 0.079), (0.16, 0.21, 0.14), tail
                    )
                )


def _frog(
    parts: dict[str, list[Instance]], frog: Frog, terrain: Terrain, elapsed: float
) -> None:
    phase = min(1.0, frog.hop + elapsed * 1.72)
    travel = max(0.0, min(1.0, (phase - 0.13) / 0.76))
    x, z = (a + (b - a) * travel for a, b in zip(frog.origin, frog.target))
    air = 4 * travel * (1 - travel)
    size = 0.53 + 0.47 * min(1, frog.age / 30)
    y = terrain.surface_height(x, z) + size * air * 0.51
    pitch = 0.51 * air * cos(pi * travel)
    sy, cy = sin(frog.yaw), cos(frog.yaw)
    sp, cp = sin(pitch), cos(pitch)
    mottled = 0.92 + (frog.id % 5) * 0.048
    skin = (0.34 * mottled, 0.44 * mottled, 0.15)
    flank = (0.24 * mottled, 0.36 * mottled, 0.125)
    eye, pupil = (0.74, 0.64, 0.29), (0.067, 0.072, 0.04)

    def part(side, height, forward, scale, color, turn=0.0, bend=0.0):
        height, forward = cp * height + sp * forward, -sp * height + cp * forward
        parts["body"].append(
            Instance(
                (
                    x + size * (side * cy + forward * sy),
                    y + size * height,
                    z + size * (-side * sy + forward * cy),
                ),
                tuple(axis * size for axis in scale),
                color,
                frog.yaw + turn,
                pitch + bend,
            )
        )

    tuck = 0.055 if phase < 0.13 else 0.0
    part(0, 0.23 - tuck, -0.05, (0.26, 0.17, 0.36), flank)
    parts.setdefault("mammal_torso", []).append(
        Instance(
            (
                x + size * (0.0 * cy + (-0.02) * sy),
                y + size * (cp * (0.23 - tuck) + sp * (-0.02)),
                z + size * (-0.0 * sy + (-sp * (0.23 - tuck) + cp * (-0.02)) * cy),
            ),
            (0.24 * size, 0.17 * size, 0.36 * size),
            skin,
            frog.yaw,
            pitch,
        )
    )
    part(0, 0.13 - tuck, 0.24, (0.22, 0.068, 0.16), (0.61, 0.61, 0.36))
    for side in (-1, 1):
        part(side * 0.18, 0.32 - tuck, 0.25, (0.10, 0.088, 0.102), eye)
        part(side * 0.205, 0.346 - tuck, 0.32, (0.057, 0.049, 0.036), pupil)
        # Articulated hind leg extending back during mid-leap and tucking cleanly on landing
        kick = 0.68 * air
        hip = (
            x + size * (side * 0.20 * cy - 0.16 * sy),
            y + size * (0.17 - tuck),
            z + size * (-side * 0.20 * sy - 0.16 * cy),
        )
        knee_local = (side * 0.32, 0.22 + kick * 0.05, -0.08 - kick * 0.36)
        ankle_local = (side * 0.30, 0.05 + kick * 0.08, -0.26 - kick * 0.56)
        for seg_a, seg_b, col in (
            (hip, (x + size * (knee_local[0] * cy + knee_local[2] * sy), y + size * knee_local[1], z + size * (-knee_local[0] * sy + knee_local[2] * cy)), skin),
            (
                (x + size * (knee_local[0] * cy + knee_local[2] * sy), y + size * knee_local[1], z + size * (-knee_local[0] * sy + knee_local[2] * cy)),
                (x + size * (ankle_local[0] * cy + ankle_local[2] * sy), y + size * ankle_local[1], z + size * (-ankle_local[0] * sy + ankle_local[2] * cy)),
                flank,
            ),
        ):
            dx_l, dy_l, dz_l = seg_b[0] - seg_a[0], seg_b[1] - seg_a[1], seg_b[2] - seg_a[2]
            mid_p = ((seg_a[0] + seg_b[0]) * 0.5, (seg_a[1] + seg_b[1]) * 0.5, (seg_a[2] + seg_b[2]) * 0.5)
            lp = atan2(-(dx_l * sy + dz_l * cy), dy_l)
            ll = (dx_l * dx_l + dy_l * dy_l + dz_l * dz_l) ** 0.5 * 0.5 + 0.035 * size
            parts.setdefault("limb", []).append(Instance(mid_p, (0.068 * size, ll, 0.068 * size), col, frog.yaw, lp))
        part(
            side * 0.13,
            0.082 + air * 0.07,
            0.30,
            (0.048, 0.065, 0.135),
            skin,
            side * 0.22,
            air * 0.31,
        )
