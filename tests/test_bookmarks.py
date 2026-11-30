import json

import pytest

from biome_sim.bookmarks import Bookmark, View, load, save
from biome_sim.scenario import Scenario


def bookmark() -> Bookmark:
    return Bookmark(
        2026, 125, Scenario.NO_BEES, View((-7, 2, -14), 0.9, 0.4, 13, False, 2)
    )


def test_bookmarks_round_trip_and_use_distinct_names(tmp_path) -> None:
    state = bookmark()
    first, second = save(state, tmp_path), save(state, tmp_path)
    assert first != second and load(first) == load(second) == state
    assert sorted(tmp_path.iterdir()) == sorted([first, second])


@pytest.mark.parametrize(
    "field,value",
    [("tick", -1), ("seed", True), ("scenario", "unknown"), ("version", True)],
)
def test_bookmark_rejects_invalid_fields(tmp_path, field, value) -> None:
    path = save(bookmark(), tmp_path)
    data = json.loads(path.read_text())
    data[field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load(path)


def test_bookmark_rejects_nonfinite_camera_values(tmp_path) -> None:
    path = save(bookmark(), tmp_path)
    data = json.loads(path.read_text())
    data["view"]["target"] = [0, 0, float("nan")]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load(path)
