"""Animated coastal fish and their submerged feeding grounds."""

from math import cos, pi, sin, tau

from biome_sim.aquatic import AquaticLife
from biome_sim.render.mesh import Instance

COLORS = (
    (0.37, 0.66, 0.66),
    (0.60, 0.71, 0.66),
    (0.64, 0.51, 0.36),
    (0.44, 0.61, 0.79),
)


def _angle_diff(target: float, current: float) -> float:
    return (target - current + pi) % tau - pi


def draw_fish_models(
    parts: dict[str, list[Instance]],
    life: AquaticLife,
    time: float,
    elapsed: float,
    step_dt: float = 0.125,
) -> None:
    alpha = min(1.0, max(0.0, elapsed / max(1e-6, step_dt)))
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
            x = fish.prev_x + (fish.x - fish.prev_x) * alpha
            z = fish.prev_z + (fish.z - fish.prev_z) * alpha
            floor = life.terrain.surface_height(x, z)
            if floor >= -1.35:
                x, z = fish.x, fish.z
                floor = life.terrain.surface_height(x, z)
            y_interp = fish.prev_y + (fish.y - fish.prev_y) * alpha
            y = max(floor + 0.43, min(-0.28, y_interp))
            yaw = fish.prev_yaw + _angle_diff(fish.yaw, fish.prev_yaw) * alpha
            pitch = fish.prev_pitch + (fish.pitch - fish.prev_pitch) * alpha
            roll = fish.prev_roll + (fish.roll - fish.prev_roll) * alpha
            sy, cy = sin(yaw), cos(yaw)
            sp, cp = sin(pitch), cos(pitch)
            sr, cr = sin(roll), cos(roll)
            size = 0.62 + 0.38 * min(1, fish.age / 24)
            phase = fish.swim_phase + (alpha - 1.0) * step_dt * (4.6 + fish.speed * 2.5)
            amp = 0.12 + min(0.14, fish.speed * 0.03)
            swing = amp * sin(phase)

            def part(
                shape: str,
                side: float,
                height: float,
                forward: float,
                scale: tuple[float, float, float],
                part_color: tuple[float, float, float],
                *,
                yaw_off: float = 0.0,
                pitch_off: float = 0.0,
                roll_off: float = 0.0,
            ) -> None:
                s_r, h_r = cr * side - sr * height, sr * side + cr * height
                h_p, f_p = cp * h_r + sp * forward, -sp * h_r + cp * forward
                px = x + size * (s_r * cy + f_p * sy)
                pz = z + size * (-s_r * sy + f_p * cy)
                py = y + size * h_p
                parts.setdefault(shape, []).append(
                    Instance(
                        (px, py, pz),
                        tuple(axis * size for axis in scale),
                        part_color,
                        yaw + yaw_off,
                        pitch + pitch_off,
                        roll=roll + roll_off,
                    )
                )

            part("fish_body", 0.0, 0.0, 0.0, (0.175, 0.22, 0.58), color)
            part(
                "fish_tail",
                swing * 0.42,
                0.0,
                -0.46,
                (0.085, 0.165, 0.26),
                color,
                yaw_off=swing * 1.7,
            )
            part(
                "fin_blade",
                0.0,
                0.18,
                -0.02,
                (0.08, 0.20, 0.24),
                (0.30, 0.51, 0.54),
                pitch_off=-0.18,
            )
            for side in (-1, 1):
                pect_roll = -side * (1.28 + 0.18 * sin(phase + 0.7))
                part(
                    "fin_blade",
                    side * 0.14,
                    -0.05,
                    0.18,
                    (0.06, 0.16, 0.14),
                    (0.45, 0.72, 0.74),
                    pitch_off=-0.15,
                    roll_off=pect_roll,
                )
                part(
                    "body",
                    side * 0.125,
                    0.045,
                    0.34,
                    (0.044, 0.044, 0.044),
                    (0.069, 0.105, 0.101),
                )
