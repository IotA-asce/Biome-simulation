"""Local, versioned camera and seed bookmarks for deterministic replay."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from biome_sim.scenario import Scenario

BOOKMARK_FORMAT = 1
BOOKMARK_DIRECTORY = Path("replays")


@dataclass(frozen=True, slots=True)
class View:
    target: tuple[float, float, float]
    yaw: float
    pitch: float
    distance: float
    underwater: bool
    selected: int | None = None


@dataclass(frozen=True, slots=True)
class Bookmark:
    seed: int
    tick: int
    scenario: Scenario
    view: View


def save(bookmark: Bookmark, directory: Path = BOOKMARK_DIRECTORY) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    suffix = uuid4().hex
    path = directory / f"seed-{bookmark.seed}-tick-{bookmark.tick}-{suffix}.json"
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=directory,
            prefix=".replay-",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary = Path(file.name)
            json.dump(
                {"version": BOOKMARK_FORMAT, **asdict(bookmark)},
                file,
                indent=2,
                allow_nan=False,
            )
            file.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def _number(value: object) -> float:
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError("camera coordinates must be finite numbers")
    return float(value)


def load(path: Path) -> Bookmark:
    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    if (
        not isinstance(data, dict)
        or type(data.get("version")) is not int
        or data["version"] != BOOKMARK_FORMAT
    ):
        raise ValueError("unsupported replay bookmark format")
    seed, tick = data.get("seed"), data.get("tick")
    if (
        type(seed) is not int
        or not 0 <= seed <= 0xFFFFFFFF
        or type(tick) is not int
        or tick < 0
    ):
        raise ValueError("replay bookmark needs a valid seed and nonnegative tick")
    scenario = Scenario(data.get("scenario"))
    camera = data.get("view")
    if not isinstance(camera, dict) or type(camera.get("underwater")) is not bool:
        raise ValueError("invalid replay camera")
    target = camera.get("target")
    if not isinstance(target, list) or len(target) != 3:
        raise ValueError("invalid replay camera target")
    yaw, pitch, distance = (
        _number(camera.get(key)) for key in ("yaw", "pitch", "distance")
    )
    if not -1.24 <= pitch <= 1.37 or not 5 <= distance <= 520:
        raise ValueError("replay camera is outside view limits")
    selected = camera.get("selected")
    if selected is not None and (type(selected) is not int or selected < 1):
        raise ValueError("invalid selected animal in replay")
    view = View(
        tuple(_number(axis) for axis in target),
        yaw,
        pitch,
        distance,
        camera["underwater"],
        selected,
    )
    return Bookmark(seed, tick, scenario, view)
