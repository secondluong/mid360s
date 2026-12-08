"""The walls as the page is sent them: python3 test_walls_page.py (in the container; or pytest)."""

import math

import server


def near(got, want, tol=0.011):
    return len(got) == len(want) and all(abs(g - w) <= tol for g, w in zip(got, want))


def test_walls_are_turned_into_the_page_s_frame_floor_and_all():
    """After 重置 the page's frame is not the map's: walls, doorways, windows
    and the floor under them are turned and moved as the points are."""
    hub = server.Hub(voxel=0.1, max_points=1000)
    said = {
        "type": "walls", "v": 1, "frame": "map-1", "t": 5.0, "tile": 8.0,
        "floors": [{"id": 0, "z": 1.0, "z0": -0.3, "z1": 2.5, "ceiling": True}],
        "tiles": [{"f": 0, "x": 0, "y": 0, "s": [[2.0, 4.0, 4.0, 4.0]], "d": [[4.0, 4.0, 5.0, 4.0, 1.8]],
                   "g": [[2.0, 4.0, 2.0, 6.0, 1.5]], "w": [[5.5, 4.0, 6.5, 4.0, 0.6, 1.9]]},
                  {"f": 0, "x": 1, "y": 0, "s": [], "g": [[8.0, 4.0, 16.0, 4.0, 8.0]]}],     # floor and no wall on it
    }
    hub.on_walls(said)
    (page,) = hub.walls_so_far()
    assert page["tiles"] == said["tiles"] and page["floors"] == said["floors"]      # no 重置 yet: as the device said

    # Facing +y at (2, 3, 1): a metre ahead is +x on the page.
    hub._raw_pose = {"p": [2.0, 3.0, 1.0], "q": [0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)]}
    hub.reset_map()
    hub.on_walls(said)
    (page,) = hub.walls_so_far()
    assert page["floors"] == [{"id": 0, "z": 0.0, "z0": -1.3, "z1": 1.5, "ceiling": True}], page["floors"]
    tile, only = page["tiles"]
    assert near(tile["s"][0], [1.0, 0.0, 1.0, -2.0]), tile
    assert near(tile["d"][0], [1.0, -2.0, 1.0, -3.0, 0.8]), tile
    assert near(tile["w"][0], [1.0, -3.5, 1.0, -4.5, -0.4, 0.9]), tile
    # A strip of floor: its middle line turned with the walls, its width as it was.
    assert near(tile["g"][0], [1.0, 0.0, 3.0, 0.0, 1.5]), tile
    assert only["s"] == [] and near(only["g"][0], [1.0, -6.0, 1.0, -14.0, 8.0]), only


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  ", name)
