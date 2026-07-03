import numpy as np


def resample_3d_curve(points, count):
    points = np.asarray(points, dtype=float)
    if len(points) == count:
        return points
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(distances)])
    if cumulative[-1] == 0:
        return np.repeat(points[:1], count, axis=0)
    target = np.linspace(0, cumulative[-1], count)
    return np.column_stack(
        [np.interp(target, cumulative, points[:, axis]) for axis in range(points.shape[1])]
    )


def diff_recover(line_diff):
    points = np.zeros((line_diff.shape[0] + 1, line_diff.shape[1]), dtype=line_diff.dtype)
    points[1:] = np.cumsum(line_diff, axis=0)
    return points
