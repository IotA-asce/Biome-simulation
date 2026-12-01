from __future__ import annotations

from math import cos, exp, hypot, pi, sin, tau
from pathlib import Path

import moderngl
import pygame

from biome_sim.birds import Colony
from biome_sim.bookmarks import Bookmark, View, save
from biome_sim.director import StoryDirector
from biome_sim.habitat import Cell, Habitat
from biome_sim.life import STEP, Animal, LifeSimulation, Species
from biome_sim.raptors import Hawk
from biome_sim.replay import advance_to, build_world
from biome_sim.replay import random_seed as _random_seed
from biome_sim.render.camera import OrbitCamera
from biome_sim.render.history import (
    HistoryView,
    draw_history,
    history_region,
    history_tab_at,
)
from biome_sim.render.life import draw_life_hud
from biome_sim.render.models import motion
from biome_sim.render.observer import (
    GUIDE,
    control_at,
    draw_guide,
    draw_toolbar,
    guide_region,
    guide_row_limit,
    toolbar_layout,
)
from biome_sim.render.overview import Overview, map_region, world_position
from biome_sim.render.scene import Scene
from biome_sim.render.story_ui import (
    draw_story_banner,
    draw_story_feed,
    story_feed_event_at,
    story_feed_layout,
)
from biome_sim.scenario import Scenario
from biome_sim.soundscape import Soundscape
from biome_sim.story import format_markdown_chronicle
from biome_sim.vegetation.vegetation import VegetationField


def export_live_chronicle(
    sim: LifeSimulation, seed: int, directory: Path = Path("chronicles")
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"chronicle_seed{seed}_{int(sim.time)}s.md"
    path.write_text(format_markdown_chronicle(sim, seed), encoding="utf-8")
    return path


def _colony_target(colony: Colony) -> tuple[float, float, float]:
    bird = colony.birds[0] if colony.birds else None
    x, y, z = bird.position if bird else colony.nest
    return x, y + (0.25 if bird else 0.85), z


def notable_hero(sim: LifeSimulation) -> Animal | None:
    if not sim.animals:
        return None
    return max(
        sim.animals.values(),
        key=lambda a: (len(a.biography.milestones), a.biography.offspring, a.age),
    )


def _create_window(hidden: bool) -> moderngl.Context:
    for attr, value in (
        (pygame.GL_CONTEXT_MAJOR_VERSION, 3),
        (pygame.GL_CONTEXT_MINOR_VERSION, 3),
        (pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE),
        (pygame.GL_CONTEXT_FLAGS, pygame.GL_CONTEXT_FORWARD_COMPATIBLE_FLAG),
    ):
        pygame.display.gl_set_attribute(attr, value)
    flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE
    pygame.display.set_mode((1200, 800), flags | (pygame.HIDDEN if hidden else 0))
    return moderngl.create_context(require=330)


def run(
    initial_seed: int | None = None,
    *,
    hidden: bool = False,
    initial_tick: int = 0,
    scenario: Scenario = Scenario.NATURAL,
    initial_view: View | None = None,
) -> None:
    pygame.display.init()
    pygame.font.init()
    try:
        _run(
            initial_seed,
            hidden=hidden,
            initial_tick=initial_tick,
            scenario=scenario,
            initial_view=initial_view,
        )
    finally:
        pygame.quit()


def _run(
    initial_seed: int | None,
    *,
    hidden: bool,
    initial_tick: int,
    scenario: Scenario,
    initial_view: View | None,
) -> None:
    ctx = _create_window(hidden)
    pygame.display.set_caption("Biome Simulation")
    scene = Scene(ctx)
    audio = Soundscape(enabled=not hidden)
    font = pygame.font.SysFont(None, 19)
    seed = _random_seed() if initial_seed is None else initial_seed & 0xFFFFFFFF
    terrain, life = build_world(seed, scenario)

    def replay_progress() -> bool:
        pygame.display.set_caption(
            f"Biome Simulation · Replaying {life.time:.0f}/{initial_tick * STEP:.0f}s"
        )
        return all(
            event.type != pygame.QUIT
            and not (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE)
            for event in pygame.event.get()
        )

    if initial_tick:
        if not advance_to(life, initial_tick, replay_progress):
            return
        pygame.display.set_caption("Biome Simulation")
    vegetation = VegetationField(terrain)
    scene.load_world(terrain, vegetation, life)
    cam = OrbitCamera(yaw=0.9, pitch=0.65, distance=115.0, fov_deg=56.0, near=0.12)

    def center() -> None:
        cam.pitch = 0.65
        span = terrain.params.size
        if life.focus is None:
            cam.target, cam.distance = (0.0, 0.0, 0.0), span * 0.74
        else:
            x, z = life.habitat.position(life.focus)
            cam.target = x, terrain.surface_height(x, z) + 1, z
            cam.distance = span * 0.54

    center()
    paused = initial_tick > 0
    following = wireframe = underwater = False
    vegetation_visible = metrics_visible = True
    guide_visible = False
    guide_offset = 0
    history_visible = False
    history_view = HistoryView.LAND
    map_visible = False
    overview: Overview | None = None
    selected: int | None = None
    hive_cursor = pool_cursor = -1
    focused_pool: Cell | None = None
    school_cursor = -1
    tracked_school: int | None = None
    colony_cursor = -1
    tracked_colony: Colony | None = None
    hawk_cursor = wolf_cursor = landmark_cursor = -1
    tracked_hawk: Hawk | None = None
    director = StoryDirector()
    story_feed_visible = True
    if initial_view is not None:
        cam.target, cam.yaw, cam.pitch, cam.distance = (
            initial_view.target,
            initial_view.yaw,
            initial_view.pitch,
            initial_view.distance,
        )
        underwater, selected = initial_view.underwater, initial_view.selected
        paused = True
    notice = ""
    notice_time = 0.0
    elapsed = 0.0
    speed = 1
    speeds = {pygame.K_1: 1, pygame.K_2: 4, pygame.K_3: 12}
    speed_controls = {value: key for key, value in speeds.items()}
    scales, scale_index = (1.0, 0.75, 0.5), 0
    clock = pygame.time.Clock()
    pressed_at: tuple[int, int] | None = None
    dragged = False
    map_press = guide_press = history_press = feed_press = False
    cinema_mode = screenshot_pending = False
    control_press: int | None = None
    hud: pygame.Surface | None = None
    running = True
    while running:
        window = pygame.display.get_window_size()
        controls = toolbar_layout(window)
        toolbar_top = controls[0][2].top
        map_bottom = max(94, window[1] - toolbar_top + 43)
        guide_bounds = guide_region(window, toolbar_top)
        history_bottom = max(55, window[1] - toolbar_top + 16)
        history_bounds = history_region(window, history_bottom)
        guide_offset = min(
            guide_offset, max(0, len(GUIDE) - guide_row_limit(guide_bounds))
        )
        frame_seconds = min(0.25, clock.tick(60) / 1000)
        pick: tuple[int, int] | None = None
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                key = event.key
                if key == pygame.K_ESCAPE:
                    running = False
                elif key == pygame.K_r:
                    seed = _random_seed()
                    terrain.regenerate(seed)
                    vegetation.regenerate(terrain)
                    life = LifeSimulation(
                        Habitat.from_terrain(terrain),
                        seed,
                        terrain=terrain,
                        scenario=scenario,
                    )
                    scene.load_world(terrain, vegetation, life)
                    selected, following, elapsed = None, False, 0.0
                    hive_cursor = school_cursor = colony_cursor = pool_cursor = -1
                    hawk_cursor = wolf_cursor = landmark_cursor = -1
                    tracked_school = tracked_colony = tracked_hawk = focused_pool = None
                    underwater = False
                    overview = None
                    pick = None
                    director.reset()
                    center()
                    clock.tick()
                    frame_seconds = 0
                elif key == pygame.K_SPACE:
                    paused = not paused
                    frame_seconds = 0
                elif key in speeds:
                    speed = speeds[key]
                elif key == pygame.K_PERIOD and paused:
                    life.step()
                elif key == pygame.K_TAB and life.animals:
                    tracked_colony = tracked_hawk = focused_pool = None
                    ids = list(life.animals)
                    index = ids.index(selected) + 1 if selected in life.animals else 0
                    selected = ids[index % len(ids)]
                elif key == pygame.K_f:
                    director.active = False
                    tracked_school = tracked_colony = tracked_hawk = focused_pool = None
                    underwater = False
                    if selected in life.animals:
                        following = not following
                        if following:
                            cam.distance = min(cam.distance, 15.0)
                            cam.pitch = min(cam.pitch, 0.39)
                            pose = motion(
                                life, life.animals[selected], terrain, elapsed
                            )
                            cam.target = (
                                pose.x,
                                terrain.surface_height(pose.x, pose.z) + 0.9,
                                pose.z,
                            )
                    else:
                        center()
                elif key == pygame.K_t and life.animals:
                    active = director.toggle(life)
                    tracked_school = tracked_colony = tracked_hawk = focused_pool = None
                    underwater = False
                    if active:
                        selected = director.protagonist_id
                        following = selected is not None
                        protagonist = life.animals.get(selected) if selected is not None else None
                        if protagonist is not None:
                            notice = f"Story Director: {protagonist.name} of {protagonist.clan_name}"
                            notice_time = 4.0
                    else:
                        notice = "Story Director paused"
                        notice_time = 2.5
                elif key == pygame.K_y and life.animals:
                    chosen = director.cycle_protagonist(life)
                    if chosen is not None:
                        selected = chosen.id
                        following, underwater = True, False
                        tracked_school = tracked_colony = tracked_hawk = focused_pool = None
                        cam.distance, cam.pitch = 12.0, 0.34
                        notice = f"Following {chosen.name} of {chosen.clan_name}"
                        notice_time = 4.0
                elif key == pygame.K_o:
                    story_feed_visible = not story_feed_visible
                elif key == pygame.K_e:
                    cinema_mode = not cinema_mode
                    if not cinema_mode:
                        notice = "HUD restored"
                        notice_time = 1.8
                elif key == pygame.K_F12:
                    screenshot_pending = True
                elif key == pygame.K_q and life.landmarks.landmarks:
                    director.active = False
                    tracked_school = tracked_colony = tracked_hawk = focused_pool = selected = None
                    following = underwater = False
                    landmark_cursor = (landmark_cursor + 1) % len(life.landmarks.landmarks)
                    lm = life.landmarks.landmarks[landmark_cursor]
                    cam.target = (
                        lm.x,
                        max(1.0, terrain.surface_height(lm.x, lm.z) + 1.8),
                        lm.z,
                    )
                    cam.distance = 36.0 if lm.kind == "peak" else 24.0
                    cam.pitch = 0.36
                    notice = f"Landmark: {lm.name} ({lm.kind})"
                    notice_time = 4.0
                elif key == pygame.K_F9:
                    try:
                        out_path = export_live_chronicle(life, seed)
                        notice = f"Chronicle saved: {out_path}"
                    except OSError:
                        notice = "Could not save chronicle"
                    notice_time = 4.0
                elif key == pygame.K_b and life.pollination.hives:
                    director.active = False
                    tracked_school = tracked_colony = tracked_hawk = focused_pool = None
                    underwater = False
                    hives = sorted(life.pollination.hives)
                    hive_cursor = (hive_cursor + 1) % len(hives)
                    x, z = life.habitat.position(hives[hive_cursor])
                    cam.target = x, terrain.surface_height(x, z) + 0.85, z
                    cam.distance, cam.pitch = 10.0, 0.42
                    selected, following = None, False
                elif (
                    key == pygame.K_j
                    and life.aquatic is not None
                    and life.aquatic.schools
                ):
                    director.active = False
                    tracked_colony = tracked_hawk = focused_pool = None
                    schools = life.aquatic.schools
                    active = [
                        index for index, school in enumerate(schools) if school.fish
                    ] or list(range(len(schools)))
                    school_cursor = (school_cursor + 1) % len(active)
                    tracked_school = active[school_cursor]
                    cam.target = schools[tracked_school].center()
                    cam.distance, cam.pitch = 9.5, 0.12
                    selected, following, underwater = None, False, True
                elif key == pygame.K_k and life.coastal and life.coastal.colonies:
                    director.active = False
                    colonies = life.coastal.colonies
                    colony_cursor = (colony_cursor + 1) % len(colonies)
                    tracked_colony = colonies[colony_cursor]
                    tracked_school = tracked_hawk = selected = focused_pool = None
                    following = underwater = False
                    cam.target = _colony_target(tracked_colony)
                    cam.distance, cam.pitch = 11.8, 0.23
                elif key == pygame.K_l and life.pools.basins:
                    director.active = False
                    sites = list(life.pools.basins)
                    pool_cursor = (pool_cursor + 1) % len(sites)
                    cell = focused_pool = sites[pool_cursor]
                    x, z = life.habitat.position(cell)
                    cam.target = x, life.pools.basins[cell].floor + 0.15, z
                    cam.distance, cam.pitch = 8.5, 0.53
                    tracked_school = tracked_colony = tracked_hawk = selected = None
                    following = underwater = False
                elif key == pygame.K_x:
                    director.active = False
                    wolves = [
                        a for a in life.animals.values() if a.species == Species.WOLF and not a.sheltered
                    ] or [a for a in life.animals.values() if a.species == Species.WOLF]
                    if wolves:
                        wolf_cursor = (wolf_cursor + 1) % len(wolves)
                        selected = wolves[wolf_cursor].id
                        following, underwater = True, False
                        tracked_school = tracked_colony = tracked_hawk = focused_pool = None
                        cam.distance, cam.pitch = 13.0, 0.32
                elif key == pygame.K_c and life.hawks and life.hawks.hawks:
                    director.active = False
                    hawks = life.hawks.hawks
                    hawk_cursor = (hawk_cursor + 1) % len(hawks)
                    tracked_hawk = hawks[hawk_cursor]
                    tracked_school = tracked_colony = selected = focused_pool = None
                    following = underwater = False
                    cam.target = tracked_hawk.position
                    cam.distance, cam.pitch = 13.5, 0.28
                elif key == pygame.K_z and life.animals:
                    director.active = False
                    hero = notable_hero(life)
                    if hero is not None:
                        selected = hero.id
                        following, underwater = True, False
                        tracked_school = tracked_colony = tracked_hawk = focused_pool = None
                        cam.distance, cam.pitch = 12.0, 0.34
                        notice = f"Following {hero.name or f'#{hero.id}'} of {hero.clan_name or 'the island'} ({hero.species.value})"
                        notice_time = 4.0
                elif key == pygame.K_F5:
                    view = View(
                        cam.target,
                        cam.yaw,
                        cam.pitch,
                        cam.distance,
                        underwater
                        or (tracked_colony is not None and cam.target[1] < 0),
                        selected,
                    )
                    try:
                        path = save(Bookmark(seed, life.ticks, scenario, view))
                        notice = f"Replay saved in {path.parent}/"
                        print(path)
                    except (OSError, ValueError):
                        notice = "Replay could not be saved"
                    notice_time = 4.0
                elif key == pygame.K_n:
                    audio.toggle()
                elif key == pygame.K_h:
                    if getattr(event, "mod", 0) & pygame.KMOD_SHIFT:
                        history_view = history_view.next()
                        history_visible = True
                    else:
                        history_visible = not history_visible
                    if history_visible:
                        map_visible = guide_visible = False
                elif key == pygame.K_m:
                    map_visible = not map_visible
                    if map_visible:
                        history_visible = guide_visible = False
                elif key == pygame.K_i:
                    metrics_visible = not metrics_visible
                elif key == pygame.K_SLASH:
                    guide_visible = not guide_visible
                    if guide_visible:
                        guide_offset = 0
                        history_visible = map_visible = False
                elif guide_visible and key in (pygame.K_PAGEUP, pygame.K_PAGEDOWN):
                    guide_offset = max(
                        0, guide_offset + (3 if key == pygame.K_PAGEDOWN else -3)
                    )
                elif key == pygame.K_HOME:
                    director.active = False
                    following = False
                    tracked_school = tracked_colony = tracked_hawk = focused_pool = None
                    underwater = False
                    center()
                elif key == pygame.K_g:
                    wireframe = not wireframe
                elif key == pygame.K_u:
                    underwater = not underwater
                    if not underwater and tracked_school is not None:
                        tracked_school = None
                        center()
                elif key == pygame.K_v:
                    vegetation_visible = not vegetation_visible
                elif key == pygame.K_p:
                    scale_index = (scale_index + 1) % len(scales)
            elif event.type == pygame.MOUSEWHEEL:
                if guide_visible and guide_bounds.collidepoint(pygame.mouse.get_pos()):
                    guide_offset = max(0, guide_offset - event.y)
                else:
                    cam.distance = min(520.0, max(5.0, cam.distance * 0.9**event.y))
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                pressed_at = event.pos
                dragged = False
                control_press = None if cinema_mode else control_at(controls, event.pos)
                guide_press = not cinema_mode and guide_visible and guide_bounds.collidepoint(event.pos)
                history_press = not cinema_mode and history_visible and history_bounds.collidepoint(
                    event.pos
                )
                map_press = not cinema_mode and map_visible and map_region(window, map_bottom).collidepoint(
                    event.pos
                )
                feed_box = (
                    story_feed_layout(window, font, life, toolbar_top)
                    if (
                        not cinema_mode
                        and story_feed_visible
                        and not guide_visible
                        and not map_visible
                        and not history_visible
                    )
                    else None
                )
                feed_press = feed_box is not None and feed_box[0].collidepoint(event.pos)
            elif (
                event.type == pygame.MOUSEMOTION
                and pressed_at is not None
                and not map_press
                and not guide_press
                and not history_press
                and not feed_press
                and control_press is None
            ):
                if dragged or pygame.Vector2(event.pos).distance_to(pressed_at) > 4:
                    dragged = True
                    cam.yaw += event.rel[0] * 0.007
                    cam.pitch -= event.rel[1] * 0.007
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                if pressed_at is not None and not dragged:
                    if control_press is not None:
                        if control_at(controls, event.pos) == control_press:
                            pygame.event.post(
                                pygame.event.Event(pygame.KEYDOWN, key=control_press)
                            )
                    elif feed_press:
                        clicked_ev = story_feed_event_at(
                            window, font, life, toolbar_top, event.pos
                        )
                        if clicked_ev is not None:
                            director.active = False
                            tracked_school = tracked_colony = tracked_hawk = focused_pool = None
                            underwater = False
                            target_id = (
                                clicked_ev.actor_id
                                if clicked_ev.actor_id in life.animals
                                else (
                                    clicked_ev.partner_id
                                    if clicked_ev.partner_id in life.animals
                                    else None
                                )
                            )
                            if target_id is not None:
                                chosen = life.animals[target_id]
                                selected = target_id
                                following = True
                                cam.distance, cam.pitch = 12.0, 0.34
                                notice = f"Jumped to {chosen.name} ({chosen.clan_name})"
                                notice_time = 3.5
                            else:
                                notice = f"{clicked_ev.actor_name} is no longer on the island"
                                notice_time = 3.0
                    elif map_press:
                        bounds = map_region(window, map_bottom)
                        if map_visible and bounds.collidepoint(event.pos):
                            x, z = world_position(
                                bounds, terrain.params.size, event.pos
                            )
                            floor = terrain.surface_height(x, z)
                            cam.target = (
                                x,
                                (floor if underwater else max(0, floor)) + 0.9,
                                z,
                            )
                            cam.distance, cam.pitch = 36.0, 0.56
                            selected, following = None, False
                            director.active = False
                            tracked_school = tracked_colony = focused_pool = None
                    elif history_press:
                        view = history_tab_at(history_bounds, event.pos)
                        if view is not None and view == history_tab_at(
                            history_bounds, pressed_at
                        ):
                            history_view = view
                    elif not guide_press:
                        pick = event.pos
                pressed_at = control_press = None
                map_press = guide_press = history_press = feed_press = False
        if not running:
            break
        if not paused:
            elapsed += frame_seconds * speed
            while elapsed >= STEP:
                life.step()
                elapsed -= STEP
        keys = pygame.key.get_pressed()
        cam.yaw += (keys[pygame.K_RIGHT] - keys[pygame.K_LEFT]) * frame_seconds * 1.6
        cam.pitch += (keys[pygame.K_DOWN] - keys[pygame.K_UP]) * frame_seconds * 1.6
        cam.pitch = max(-1.24, min(1.37, cam.pitch))
        side = keys[pygame.K_d] - keys[pygame.K_a]
        forward = keys[pygame.K_w] - keys[pygame.K_s]
        if side or forward:
            director.active = False
            following = False
            tracked_school = tracked_colony = tracked_hawk = focused_pool = None
            pace = min(95.0, max(11.0, cam.distance * 0.62))
            if keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]:
                pace *= 1.8
            stride = frame_seconds * pace / hypot(side, forward)
            dx = (side * sin(cam.yaw) - forward * cos(cam.yaw)) * stride
            dz = (-side * cos(cam.yaw) - forward * sin(cam.yaw)) * stride
            half = terrain.params.size / 2
            x = max(-half, min(half, cam.target[0] + dx))
            z = max(-half, min(half, cam.target[2] + dz))
            floor = terrain.surface_height(x, z)
            y = (floor if underwater else max(0.0, floor)) + 0.9
            cam.target = (
                x,
                cam.target[1] + (y - cam.target[1]) * (1 - exp(-frame_seconds * 8)),
                z,
            )
        if director.active:
            sim_dt = 0.0 if paused else frame_seconds * speed
            goal = director.update(life, terrain, elapsed, sim_dt, cam.yaw)
            selected = director.protagonist_id
            following = selected is not None
            if goal is not None:
                t_blend = 1 - exp(-frame_seconds * 9)
                cam.target = tuple(
                    a + (b - a) * t_blend for a, b in zip(cam.target, goal.target)
                )
                c_blend = 1 - exp(-frame_seconds * 5)
                cam.distance += (goal.distance - cam.distance) * c_blend
                cam.pitch += (goal.pitch - cam.pitch) * c_blend
                if goal.yaw is not None and not dragged:
                    yaw_diff = (goal.yaw - cam.yaw + pi) % tau - pi
                    cam.yaw += yaw_diff * (1 - exp(-frame_seconds * 4.5))
                if goal.banner:
                    notice = goal.banner
                    notice_time = 4.0
        animal = life.animals.get(selected)
        if animal is None and not director.active:
            selected, following = None, False
        elif animal is not None and following and not director.active:
            pose = motion(life, animal, terrain, elapsed)
            target = pose.x, terrain.surface_height(pose.x, pose.z) + 0.9, pose.z
            blend = 1 - exp(-frame_seconds * 9)
            cam.target = tuple(a + (b - a) * blend for a, b in zip(cam.target, target))
        if tracked_school is not None and life.aquatic is not None:
            target = life.aquatic.schools[tracked_school].center()
            blend = 1 - exp(-frame_seconds * 5)
            cam.target = tuple(a + (b - a) * blend for a, b in zip(cam.target, target))
        if tracked_colony is not None:
            target = _colony_target(tracked_colony)
            blend = 1 - exp(-frame_seconds * 8)
            cam.target = tuple(a + (b - a) * blend for a, b in zip(cam.target, target))
        if tracked_hawk is not None:
            hx, hy, hz = tracked_hawk.position
            target = hx, hy + 0.25, hz
            blend = 1 - exp(-frame_seconds * 8)
            cam.target = tuple(a + (b - a) * blend for a, b in zip(cam.target, target))
        if min(window) < 2:
            continue
        if hud is None or hud.get_size() != window:
            hud = pygame.Surface(window, pygame.SRCALPHA)
        camera_frame = cam.frame(window, terrain.surface_height)
        picked = scene.render(
            terrain,
            life,
            camera_frame,
            elapsed,
            window,
            scales[scale_index],
            selected,
            show_vegetation=vegetation_visible,
            underwater=underwater or (tracked_colony is not None and cam.target[1] < 0),
            wireframe=wireframe,
            pick=pick,
        )
        if pick is not None:
            if picked is not None:
                director.active = False
                tracked_colony = tracked_hawk = focused_pool = None
            selected = picked
            following = following and selected is not None
        hud.fill((0, 0, 0, 0))
        if not cinema_mode:
            draw_life_hud(
                hud,
                font,
                life,
                seed,
                speed,
                paused,
                selected,
                following,
                clock.get_fps(),
                tracked_colony,
                focused_pool,
                show_metrics=metrics_visible and not guide_visible,
                show_details=not guide_visible,
            )
            if history_visible:
                draw_history(
                    hud,
                    font,
                    life.history,
                    view=history_view,
                    bottom=history_bottom,
                    sim=life,
                )
            if map_visible:
                if overview is None:
                    overview = Overview(terrain)
                overview.draw(
                    hud, font, life, cam.target, selected, elapsed, bottom=map_bottom
                )
            if (
                story_feed_visible
                and not guide_visible
                and not map_visible
                and not history_visible
            ):
                draw_story_feed(
                    hud,
                    font,
                    life,
                    toolbar_top,
                    active_actor_id=selected,
                )
            if director.active and not guide_visible:
                draw_story_banner(hud, font, director, life)
            if guide_visible:
                draw_guide(hud, font, toolbar_top, guide_offset)
            active_controls = {
                key
                for key, active in (
                    (pygame.K_SPACE, paused),
                    (pygame.K_f, following),
                    (pygame.K_t, director.active),
                    (pygame.K_m, map_visible),
                    (pygame.K_h, history_visible),
                    (pygame.K_j, tracked_school is not None),
                    (pygame.K_k, tracked_colony is not None),
                    (pygame.K_l, focused_pool is not None),
                    (pygame.K_i, metrics_visible),
                    (pygame.K_SLASH, guide_visible),
                )
                if active
            }
            active_controls.add(speed_controls[speed])
            draw_toolbar(hud, font, controls, active_controls, paused=paused)
            if notice_time > 0:
                notice_time = max(0.0, notice_time - frame_seconds)
                label = font.render(notice, True, (242, 232, 193))
                top = toolbar_top - 36
                box = pygame.Rect(
                    hud.get_width() // 2 - label.get_width() // 2 - 9,
                    top,
                    label.get_width() + 18,
                    label.get_height() + 10,
                )
                pygame.draw.rect(hud, (13, 21, 24, 237), box, border_radius=5)
                hud.blit(label, (box.x + 9, box.y + 5))
        audio.update(
            life,
            camera_frame.cam_pos,
            selected,
            following=following,
            paused=paused,
            speed=speed,
        )
        scene.present(hud)
        if screenshot_pending:
            screenshot_pending = False
            fb = ctx.detect_framebuffer(0)
            raw = fb.read(components=3, alignment=1)
            snap = pygame.transform.flip(
                pygame.image.frombytes(raw, fb.size, "RGB"), False, True
            )
            out_path = Path("screenshots") / f"biome_seed{seed}_{int(life.time):04d}s.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            pygame.image.save(snap, out_path)
            notice = f"Saved {out_path}"
            notice_time = 4.0
        pygame.display.flip()
