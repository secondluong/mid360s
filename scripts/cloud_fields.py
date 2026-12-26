"""PointCloud2 views shared by the map bridge, page and MyView encoder."""

import numpy as np


# sensor_msgs/PointField datatype numbers, without importing ROS in the viewer.
_TYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


def records(msg, names, data=None):
    """A strided view, including the padding between organised scan rows."""
    fields = {f.name: f for f in msg.fields}
    order = ">" if msg.is_bigendian else "<"
    stride = msg.point_step
    row = getattr(msg, "row_step", 0) or stride * msg.width
    if stride <= 0 or row < stride * msg.width:
        raise ValueError("invalid PointCloud2 strides")
    formats, offsets = [], []
    for name in names:
        f = fields.get(name)
        if f is None or getattr(f, "count", 1) != 1:
            raise ValueError("missing or non-scalar point field: " + name)
        kind = _TYPES.get(getattr(f, "datatype", 7))
        if kind is None:
            raise ValueError("unsupported point field: " + name)
        formats.append(order + kind)
        offsets.append(f.offset)
    dtype = np.dtype(dict(names=list(names), formats=formats, offsets=offsets, itemsize=stride))
    return np.ndarray((msg.height, msg.width), dtype=dtype, strides=(row, stride),
                      buffer=msg.data if data is None else data)


def columns(points):
    """Gather scalar fields in requested order, not source byte order."""
    names = points.dtype.names
    out = np.empty((points.size, len(names)), dtype=np.float32)
    for i, name in enumerate(names):
        out[:, i] = points[name].reshape(-1)
    return out


def cloud_array(msg, names=("x", "y", "z")):
    if not msg.width or not msg.height:
        return np.empty((0, len(names)), np.float32)
    arr = columns(records(msg, names))
    finite = np.isfinite(arr)
    return arr if finite.all() else arr[finite.all(axis=1)]
