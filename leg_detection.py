"""
leg_detection.py — Stage 1 of the people-avoidance pipeline.

Input : sensor_msgs/LaserScan
Output: List[LegMeasurement]

Students implement:
  - segment_scan()   : split the point cloud into contiguous clusters
  - detect_legs()    : identify leg-pair candidates and assign covariance R
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from sensor_msgs.msg import LaserScan


@dataclass
class LegMeasurement:
    """
    One detected person expressed as a 2-D position with observation covariance.

    Coordinate frame: the laser frame (x forward, y left).

    The symmetric 2x2 measurement covariance matrix R is stored as three
    independent entries so the Kalman filter can use them directly:

        R = [[Rxx, Rxy],
             [Rxy, Ryy]]

    Fields
    ------
    x, y  : Person position in the laser frame (metres).
    Rxx   : Variance along x (m²).
    Rxy   : Cross-covariance term (m²).
    Ryy   : Variance along y (m²).
    """

    x: float
    y: float
    Rxx: float
    Rxy: float
    Ryy: float


# ---------------------------------------------------------------------------
# Utility (provided — students do not need to modify this)
# ---------------------------------------------------------------------------


def scan_to_cartesian(scan: LaserScan) -> np.ndarray:
    """
    Convert LaserScan polar readings to (x, y) Cartesian points in the laser frame.

    Invalid ranges (inf, nan, out-of-bounds) are dropped.

    Returns:
        Array of shape (N, 2).  May be empty (shape (0, 2)) if no valid readings.
    """
    angles = np.linspace(scan.angle_min, scan.angle_max, len(scan.ranges))
    ranges = np.array(scan.ranges, dtype=float)

    valid = np.isfinite(ranges) & (ranges > scan.range_min) & (ranges < scan.range_max)
    r = ranges[valid]
    a = angles[valid]
    return np.column_stack((r * np.cos(a), r * np.sin(a)))  # (N, 2)


# ---------------------------------------------------------------------------
# TODO Stage 1a — segmentation
# ---------------------------------------------------------------------------


def segment_scan(
    points: np.ndarray,
    distance_threshold: float = 0.1,
) -> List[np.ndarray]:
    """
    Split a sorted point cloud into contiguous clusters.

    Two consecutive points belong to the same segment when their Euclidean
    distance is below *distance_threshold* (metres).

    Args:
        points:             (N, 2) array of Cartesian scan points, in scan order.
        distance_threshold: Maximum gap between consecutive points in a segment (m).

    Returns:
        List of (K_i, 2) arrays, one per segment.  Empty list if points is empty.

    TODO(student): implement FH-style segmentation.
        Pseudocode:
            current_segment = [points[0]]
            for i in range(1, len(points)):
                if dist(points[i], points[i-1]) > distance_threshold:
                    yield current_segment
                    current_segment = []
                current_segment.append(points[i])
            yield current_segment
    """

    if points.size == 0:
        return []

    # Calculate Euclidean distances between consecutive points:
    # diffs shape: (N-1, 2)
    diffs = np.diff(points, axis=0)
    # dists shape: (N-1,)
    dists = np.linalg.norm(diffs, axis=1)

    # Identify indices where the gap exceeds the threshold
    # split_indices are the indices of the points that START a new segment
    split_indices = np.where(dists > distance_threshold)[0] + 1

    # Split the original points array into contiguous segments
    segments = np.split(points, split_indices)

    return [segment for segment in segments if segment.size > 0]


# ---------------------------------------------------------------------------
# TODO Stage 1b — leg detection and covariance assignment
# ---------------------------------------------------------------------------


def detect_legs(
    scan: LaserScan,
    distance_threshold: float = 0.1,
    leg_radius: float = 0.10,
    max_leg_width: float = 0.25,
) -> List[LegMeasurement]:
    """
    Detect people from a LaserScan using geometric leg-pair matching (FH style).

    Pipeline
    --------
    1. Convert scan to Cartesian via scan_to_cartesian()  [provided].
    2. Segment the point cloud into contiguous clusters via segment_scan()  [TODO].
    3. For each segment whose width matches a single leg (≈ leg_radius), mark
       it as a leg candidate.
    4. Pair leg candidates whose midpoint separation is ≤ max_leg_width; the
       person position is the midpoint of the two leg centres.
    5. Assign observation covariance R for each detected person:
       a simple range-dependent isotropic model works as a starting point —
       Rxx = Ryy = σ², Rxy = 0, where σ grows with distance from the sensor.

    Args:
        scan:               Incoming LaserScan message.
        distance_threshold: Segmentation gap threshold (m).
        leg_radius:         Expected radius of a single leg segment (m).
        max_leg_width:      Maximum distance between the centres of two paired
                            leg segments (m).

    Returns:
        List of LegMeasurement.  Returns [] until students implement the body.
    """
    points = scan_to_cartesian(scan)
    if points.shape[0] == 0:
        return []

    segments = segment_scan(points, distance_threshold=distance_threshold)
    leg_candidates = []

    # Identify leg-like segments
    for seg in segments:
        if len(seg) < 2:
            continue
        width = np.linalg.norm(seg[-1] - seg[0])
        if 0.5 * (2 * leg_radius) <= width <= max_leg_width:
            centroid = np.mean(seg, axis=0)
            leg_candidates.append(centroid)

    # Pair leg candidates into person detections
    measurements = []
    paired = set()
    num_candidates = len(leg_candidates)

    for i in range(num_candidates):
        if i in paired:
            continue
        for j in range(i + 1, num_candidates):
            if j in paired:
                continue
            dist = np.linalg.norm(leg_candidates[i] - leg_candidates[j])
            if dist <= max_leg_width:
                midpoint = (leg_candidates[i] + leg_candidates[j]) / 2.0
                paired.add(i)
                paired.add(j)

                # Range-dependent isotropic covariance modeling
                rng = np.linalg.norm(midpoint)
                angle_variance = 0.01  # Tuneable multiplier constant
                r_val = float((rng**2) * angle_variance)

                measurements.append(
                    LegMeasurement(
                        x=float(midpoint[0]),
                        y=float(midpoint[1]),
                        Rxx=r_val,
                        Rxy=0.0,
                        Ryy=r_val,
                    )
                )
                break
    return measurements
