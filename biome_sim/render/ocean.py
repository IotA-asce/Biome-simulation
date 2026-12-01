"""Animated coastal fish and their submerged feeding grounds."""

from math import atan2, cos, hypot, sin

from biome_sim.aquatic import AquaticLife
from biome_sim.render.mesh import Instance

COLORS = (
    (0.37, 0.66, 0.66),
    (0.60, 0.71, 0.66),
    (0.64, 0.51, 0.36),
    (0.44, 0.61, 0.79),
)


def draw_fish_models(
    parts: dict[str, list[Instance]], life: AquaticLife, time: float, elapsed: float
) -> None:
    for index, school in enumerate(life.schools):
        color = COLORS[index % len(COLORS)]
        x, _, z = school.anchor
        for blade in range(11):
            angle = blade * 2.4
            dist = 1.4 + (blade % 3) * 0.95
            px, pz = x + sin(angle) * dist, z + cos(angle) * dist
            floor = life.terrain.surface_height(px, pz)
            height = 0.36 + 0.68 * school.algae
            if floor < -2.4:
                sway = 0.28 + 0.09 * sin(time * 1.4 + blade)
                parts["cone"].append(
                    Instance(
                        (px, floor + height * 0.65, pz),
                        (0.078, height, 0.12),
                        (0.13, 0.44, 0.27),
                        angle,
                        sway,
                    )
                )
        for fish in school.fish:
            x = fish.x + fish.vx * elapsed
            z = fish.z + fish.vz * elapsed
            floor = life.terrain.surface_height(x, z)
            if floor >= -1.45:
                x, z = fish.x, fish.z
                floor = life.terrain.surface_height(x, z)
            y = max(floor + 0.43, min(-0.28, fish.y + fish.vy * elapsed))
            horiz_speed = hypot(fish.vx, fish.vz)
            total_speed = hypot(horiz_speed, fish.vy)
            yaw = atan2(fish.vx, fish.vz) if horiz_speed > 0.05 else fish.id * 1.7
            pitch = atan2(fish.vy, max(0.36, horiz_speed)) * 0.55
            sy, cy = sin(yaw), cos(yaw)
            size = 0.62 + 0.38 * min(1, fish.age / 24)
            freq = 6.4 + total_speed * 2.6
            amp = 0.11 + min(0.14, total_speed * 0.03)
            swing = amp * sin(time * freq + fish.id * 2.2)
            parts["body"].append(
                Instance(
                    (x, y, z),
                    (0.19 * size, 0.23 * size, 0.57 * size),
                    color,
                    yaw,
                    pitch,
                )
            )
            tail_x = x - size * (0.64 * sy - swing * cy)
            tail_z = z - size * (0.64 * cy + swing * sy)
            parts["rock"].append(
                Instance(
                    (tail_x, y, tail_z),
                    (0.06 * size, 0.20 * size, 0.24 * size),
                    color,
                    yaw + swing * 1.8,
                    pitch,
                )
            )
            parts["cone"].append(
                Instance(
                    (x, y + 0.23 * size, z),
                    (0.055 * size, 0.18 * size, 0.23 * size),
                    (0.30, 0.51, 0.54),
                    yaw,
                    -0.40,
                )
            )
            for side in (-1, 1):
                px = x + size * (0.34 * sy + side * 0.14 * cy)
                pz = z + size * (0.34 * cy - side * 0.14 * sy)
                parts["rock"].append(
                    Instance(
                        (px, y + 0.043 * size, pz),
                        (0.049 * size, 0.049 * size, 0.045 * size),
                        (0.069, 0.105, 0.101),
                        yaw,
                    )
                )
