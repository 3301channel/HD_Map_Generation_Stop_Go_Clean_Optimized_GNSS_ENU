#!/usr/bin/env python3
"""Pose manifest loading, interpolation and rigid transforms."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


POSE_FIELDS = ('time', 'x', 'y', 'z', 'roll', 'pitch', 'yaw')


def load_pose_csv(path: str | Path) -> dict[str, np.ndarray]:
    rows = []
    with Path(path).open(newline='') as stream:
        reader = csv.DictReader(stream)
        missing = [field for field in POSE_FIELDS if field not in reader.fieldnames]
        if missing:
            raise ValueError(f'{path}: missing pose columns {missing}')
        for row in reader:
            rows.append([float(row[field]) for field in POSE_FIELDS])
    values = np.asarray(rows, dtype=np.float64)
    if len(values) < 2 or np.any(np.diff(values[:, 0]) <= 0.0):
        raise ValueError(f'{path}: pose timestamps must be strictly increasing')
    return {name: values[:, index] for index, name in enumerate(POSE_FIELDS)}


class PoseInterpolator:
    def __init__(self, poses: dict[str, np.ndarray], max_gap_s: float = 1.0):
        self.times = np.asarray(poses['time'], dtype=np.float64)
        self.translation = np.column_stack([
            poses['x'], poses['y'], poses['z']]).astype(np.float64)
        self.rotation = Rotation.from_euler(
            'xyz', np.column_stack([poses['roll'], poses['pitch'], poses['yaw']]))
        self.slerp = Slerp(self.times, self.rotation)
        self.max_gap_s = float(max_gap_s)

    def at(self, times: np.ndarray):
        times = np.atleast_1d(times).astype(np.float64)
        right = np.searchsorted(self.times, times, side='right')
        valid = (right > 0) & (right < len(self.times))
        left = np.clip(right - 1, 0, len(self.times) - 1)
        right = np.clip(right, 0, len(self.times) - 1)
        spans = self.times[right] - self.times[left]
        valid &= spans > 0.0
        valid &= spans <= self.max_gap_s
        ratio = np.zeros(len(times), dtype=np.float64)
        ratio[valid] = (
            (times[valid] - self.times[left[valid]]) / spans[valid])
        valid &= (ratio >= -1e-9) & (ratio <= 1.0 + 1e-9)
        translation = np.full((len(times), 3), np.nan)
        translation[valid] = (
            self.translation[left[valid]] * (1.0 - ratio[valid, None])
            + self.translation[right[valid]] * ratio[valid, None])
        rotations = [None] * len(times)
        if np.any(valid):
            valid_times = np.clip(
                times[valid], self.times[0], self.times[-1])
            values = self.slerp(valid_times)
            for index, rotation in zip(np.flatnonzero(valid), values):
                rotations[index] = rotation
        return translation, rotations, valid, spans


def pose_matrix(x, y, z, roll, pitch, yaw) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = Rotation.from_euler('xyz', [roll, pitch, yaw]).as_matrix()
    matrix[:3, 3] = [x, y, z]
    return matrix


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return points @ matrix[:3, :3].T + matrix[:3, 3]
