import pytest

from biome_sim.render.camera import OrbitCamera


def test_surface_camera_raises_its_sightline_over_a_ridge() -> None:
    camera = OrbitCamera(target=(0, 1, 0), yaw=0, pitch=0, distance=10, near=0.12)

    def ridge(x: float, z: float) -> float:
        return 5.0 if 4 <= x <= 6 else 0.0

    frame = camera.frame((1200, 800), ridge)
    assert frame.cam_pos[1] > 11
    assert frame.cam_pos[0] == 10
    assert frame.project(camera.target)[:2] == pytest.approx((600, 400))
    assert camera.position() == (10, 1, 0)


def test_dive_retracts_before_a_shallow_wall_and_stays_submerged() -> None:
    camera = OrbitCamera(
        target=(0, -2.3, 0), yaw=0, pitch=0.12, distance=9.5, near=0.12
    )

    def shallows(x: float, z: float) -> float:
        return 1 if x >= 4 else -5.5

    frame = camera.frame((1200, 800), shallows)
    x, y, z = frame.cam_pos
    assert 1 < x < 4
    assert shallows(x, z) + 0.6 < y < -0.25
    assert frame.project(camera.target)[:2] == pytest.approx((600, 400))
