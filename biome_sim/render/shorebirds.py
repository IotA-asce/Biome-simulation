"""Visible flight, plumage, and landing poses for coastal bird colonies."""

from math import atan2, cos, hypot, pi, sin, tau

from biome_sim.birds import CoastalBirds, Flight
from biome_sim.render.mesh import Instance


def _angle_diff(target: float, current: float) -> float:
    return (target - current + pi) % tau - pi


def draw_coastal_birds(
    parts: dict[str, list[Instance]],
    life: CoastalBirds,
    time: float,
    elapsed: float,
    step_dt: float = 0.125,
) -> None:
    ivory, slate, bill = (0.86, 0.86, 0.76), (0.20, 0.26, 0.29), (0.79, 0.52, 0.18)
    alpha = min(1.0, max(0.0, elapsed / max(1e-6, step_dt)))
    for colony in life.colonies:
        nx, ny, nz = colony.nest
        parts["rock"].append(
            Instance((nx, ny + 0.13, nz), (0.71, 0.23, 0.54), (0.40, 0.32, 0.20))
        )
        for i in range(7):
            angle = i * 0.90
            parts["rock"].append(
                Instance(
                    (nx + 0.58 * cos(angle), ny + 0.24, nz + 0.43 * sin(angle)),
                    (0.21, 0.076, 0.15),
                    (0.59, 0.47, 0.31),
                    angle,
                )
            )
        for bird in colony.birds:
            roost = bird.flight == Flight.ROOST
            diving = bird.flight == Flight.DIVE
            bx0, by0, bz0 = bird.prev_position
            bx1, by1, bz1 = bird.position
            x = bx0 + (bx1 - bx0) * alpha
            y = by0 + (by1 - by0) * alpha
            z = bz0 + (bz1 - bz0) * alpha
            y = max(y, life.terrain.surface_height(x, z) + 0.31)
            yaw = bird.prev_yaw + _angle_diff(bird.yaw, bird.prev_yaw) * alpha
            pitch = bird.prev_pitch + (bird.pitch - bird.prev_pitch) * alpha
            bank = bird.prev_bank + (bird.bank - bird.prev_bank) * alpha
            sy, cy = sin(yaw), cos(yaw)
            sp, cp = sin(pitch), cos(pitch)
            sb, cb = sin(bank), cos(bank)
            size = 0.54 + 0.46 * min(1, bird.age / 27)
            glide = bird.glide_blend
            freq = 5.2 if bird.flight in (Flight.PATROL, Flight.MIGRATE) else 7.8
            phase = bird.wing_phase + (alpha - 1.0) * step_dt * freq * (1.0 - 0.78 * glide)
            if not roost:
                # Subtle aerodynamic heave opposing wing downstroke when flapping
                y -= size * 0.045 * cos(phase) * (1.0 - glide)

            def part(
                shape,
                side,
                height,
                forward,
                scale,
                color,
                *,
                roll=0.0,
                pitch_offset=0.0,
            ):
                side, height = cb * side - sb * height, sb * side + cb * height
                height, forward = (
                    cp * height + sp * forward,
                    -sp * height + cp * forward,
                )
                px = x + size * (side * cy + forward * sy)
                pz = z + size * (-side * sy + forward * cy)
                py = y + size * height
                parts.setdefault(shape, []).append(
                    Instance(
                        (px, py, pz),
                        tuple(axis * size for axis in scale),
                        color,
                        yaw,
                        pitch + pitch_offset,
                        roll=roll + bank,
                    )
                )

            part("bird_body", 0, 0, -0.06, (0.21, 0.20, 0.56), ivory)
            part("tail_fan", 0, 0.03, -0.50, (0.19 + (0.10 if bird.flight == Flight.RETURN else 0.0), 0.12, 0.28), slate)
            part("body", 0, 0.13, 0.42, (0.135, 0.135, 0.175), ivory)
            part("beak", 0, 0.09, 0.56, (0.056, 0.048, 0.18), bill, pitch_offset=0.08)
            for side in (-1, 1):
                part("body", side * 0.115, 0.18, 0.48, (0.032, 0.028, 0.030), slate)
                if roost:
                    part(
                        "mammal_torso",
                        side * 0.17,
                        0.03,
                        -0.12,
                        (0.075, 0.115, 0.34),
                        slate,
                        roll=side * 0.37,
                    )
                    part("limb", side * 0.09, -0.17, 0.04, (0.032, 0.10, 0.032), bill)
                else:
                    landing = bird.flight == Flight.RETURN
                    flap_amp = (1.0 - glide) * (0.22 if diving else 0.46) + glide * 0.04
                    dihedral = 0.09 * glide + 0.04
                    stroke_in = sin(phase) * flap_amp + dihedral
                    lag = -0.16 * cos(phase) * (1.0 - glide) + 0.04 * glide
                    outer_roll = stroke_in + lag
                    span = 0.42 if diving else 1.0
                    sh_x, sh_y, sh_z = side * 0.14, 0.045, -0.02
                    part(
                        "wing_inner_left" if side < 0 else "wing_inner_right",
                        sh_x,
                        sh_y,
                        sh_z,
                        (span, 1.0, 0.96),
                        slate,
                        roll=side * stroke_in,
                    )
                    wx = sh_x + side * 0.55 * span * cos(stroke_in)
                    wy = sh_y + 0.55 * span * sin(stroke_in)
                    part(
                        "wing_outer_left" if side < 0 else "wing_outer_right",
                        wx,
                        wy,
                        sh_z,
                        (span * 0.96, 1.0, 0.94),
                        ivory if not diving else slate,
                        roll=side * outer_roll,
                    )
                    if landing:
                        part("limb", side * 0.08, -0.18, -0.04, (0.028, 0.11, 0.028), bill, pitch_offset=0.45)
            if bird.carrying:
                part(
                    "fish_body",
                    0,
                    -0.02,
                    0.74,
                    (0.065, 0.075, 0.21),
                    (0.31, 0.62, 0.65),
                    pitch_offset=0.22,
                )
    for sx, sz, st in life.splashes:
        age = time - st
        if not 0.0 <= age < 1.8:
            continue
        fade = 1.0 - age / 1.8
        radius = 0.28 + age * 1.35
        for i in range(10):
            angle = i * (6.283185 / 10.0)
            parts["body"].append(
                Instance(
                    (sx + radius * cos(angle), 0.05, sz + radius * sin(angle)),
                    (0.11 * fade, 0.045 * fade, 0.17 * fade),
                    (0.76, 0.90, 0.94),
                    angle,
                )
            )
        if age < 0.75:
            arc_y = max(0.05, 0.52 * age - 0.65 * age * age)
            for j in range(4):
                a = j * 1.5708 + st * 2.1
                r = 0.22 + age * 1.65
                parts["body"].append(
                    Instance(
                        (sx + r * cos(a), 0.08 + arc_y, sz + r * sin(a)),
                        (0.065, 0.065, 0.065),
                        (0.86, 0.94, 0.97),
                    )
                )
