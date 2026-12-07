"""Conservative contradictions against observed rays, not a free-space map.

Only dense measured direction neighborhoods enclosing a transformed return are
evaluated. The nearest hit in that neighborhood bounds visible range; points
behind it may be occluded and are unknown. Angular interpolation can still fail
at thin structures and visibility boundaries. This is an additional rejection
signal, never sufficient evidence to accept a registration or certify coverage.
"""

import numpy as np
from scipy.spatial import cKDTree


def _finite_points(value):
    value = np.asarray(value, dtype=float)
    if value.ndim != 2 or value.shape[1] != 3:
        raise ValueError('ray point coordinates must have shape (N, 3)')
    value = value[np.isfinite(value).all(axis=1)]
    ranges = np.linalg.norm(value, axis=1)
    return value[np.isfinite(ranges) & (ranges > 1e-6)]


def _sample(points, maximum):
    return points[np.linspace(0, len(points) - 1, min(len(points), maximum), dtype=int)]


class RayEvidence:
    def __init__(self, points, *, neighbors=12, maximum_source_points=20000,
                 maximum_density_points=10000, radial_margin=.3,
                 max_angular_radius_deg=5.):
        if neighbors < 3 or int(neighbors) != neighbors:
            raise ValueError('ray neighbors must be an integer of at least three')
        if min(maximum_source_points, maximum_density_points) < 1 or any(
                int(value) != value for value in (maximum_source_points, maximum_density_points)):
            raise ValueError('ray sample limits must be positive integers')
        if not np.isfinite(radial_margin) or radial_margin < 0:
            raise ValueError('ray radial margin must be finite and nonnegative')
        if not np.isfinite(max_angular_radius_deg) or not 0 < max_angular_radius_deg <= 90.:
            raise ValueError('ray interpolation angle cap must be in (0, 90] degrees')
        self.points = _finite_points(points)
        self.neighbors = int(neighbors)
        self.maximum_source_points = int(maximum_source_points)
        self.radial_margin = float(radial_margin)
        self.max_angular_radius_deg = float(max_angular_radius_deg)
        self.ranges = np.linalg.norm(self.points, axis=1)
        self.directions = self.points / self.ranges[:, None]
        self.tree = None
        self.radius = 0.
        self.empirical_radius = 0.
        if len(self.points) >= self.neighbors:
            self.tree = cKDTree(self.directions)
            distances, _ = self.tree.query(_sample(self.directions, int(maximum_density_points)),
                                            k=self.neighbors, workers=1)
            # Derived from these actual measured directions. No hardware scan
            # step or angular cell outside the measured neighborhood is assumed.
            self.empirical_radius = float(1.5 * np.quantile(distances[:, -1], .5))
            # A sparse scan cannot make an arbitrarily large unobserved hole
            # count as locally dense. This is an interpolation limit, not a
            # presumed hardware beam step or a claim that every smaller gap is free.
            angle_cap = 2 * np.sin(np.radians(self.max_angular_radius_deg) / 2)
            self.radius = min(self.empirical_radius, float(angle_cap))

    def check(self, sourcepoints, transform, *, maximum_fraction=.05,
              minimum_support=200, minimum_contradictions=20):
        if not np.isfinite(maximum_fraction) or not 0 <= maximum_fraction <= 1:
            raise ValueError('maximum ray contradiction fraction must be in [0, 1]')
        if min(minimum_support, minimum_contradictions) < 1 or any(
                int(value) != value for value in (minimum_support, minimum_contradictions)):
            raise ValueError('ray evidence counts must be positive integers')
        transform = np.asarray(transform, dtype=float)
        if (transform.shape != (4, 4) or not np.isfinite(transform).all() or
                not np.allclose(transform[3], [0., 0., 0., 1.], atol=1e-8) or
                not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5) or
                not np.isclose(np.linalg.det(transform[:3, :3]), 1., atol=1e-5)):
            raise ValueError('ray transform must be a finite rigid SE(3) transform')
        source = _finite_points(sourcepoints)
        source = _sample(source, self.maximum_source_points) if len(source) else source
        q = source @ transform[:3, :3].T + transform[:3, 3]
        q = _finite_points(q)
        result = {'points': int(len(q)), 'target_points': int(len(self.points)),
                  'supported': 0, 'contradictions': 0, 'coverage': 0.,
                  'fraction': None, 'all_point_fraction': 0., 'excess_p95_m': None,
                  'radius_deg': float(np.degrees(2 * np.arcsin(min(1., self.radius / 2)))),
                  'empirical_radius_deg': float(np.degrees(2 * np.arcsin(min(1., self.empirical_radius / 2)))),
                  'max_angular_radius_deg': self.max_angular_radius_deg,
                  'status': 'unknown', 'rejected': False,
                  'minimum_support': int(minimum_support), 'minimum_contradictions': int(minimum_contradictions),
                  'maximum_fraction': float(maximum_fraction), 'radial_margin_m': self.radial_margin,
                  'uses_unobserved_free_space': False}
        if self.tree is None or len(q) == 0 or self.radius <= 0:
            result['unknown_reason'] = 'insufficient_measured_directions'
            return result
        ranges = np.linalg.norm(q, axis=1)
        directions = q / ranges[:, None]
        # A row whose kth neighbor is outside radius cannot have support below.
        # Bounding this exact query avoids expensive searches behind the sensor
        # without approximating or changing the accepted angular neighborhood.
        distances, indices = self.tree.query(
            directions, k=self.neighbors, workers=1,
            distance_upper_bound=np.nextafter(self.radius, np.inf))
        eligible = np.isfinite(distances[:, -1]) & (distances[:, -1] <= self.radius)
        if not np.any(eligible):
            result['unknown_reason'] = 'insufficient_angular_support'
            return result
        # Missing neighbors use index len(tree); never index these sentinel rows.
        distances, indices = distances[eligible], indices[eligible]
        directions, ranges = directions[eligible], ranges[eligible]
        neighbors = self.directions[indices]
        azimuth = np.arctan2(directions[:, 1], directions[:, 0])
        elevation = np.arcsin(np.clip(directions[:, 2], -1., 1.))
        da = (np.arctan2(neighbors[:, :, 1], neighbors[:, :, 0]) - azimuth[:, None] + np.pi) % (2 * np.pi) - np.pi
        de = np.arcsin(np.clip(neighbors[:, :, 2], -1., 1.)) - elevation[:, None]
        angles = np.sort(np.arctan2(de, da), axis=1)
        gaps = np.diff(np.column_stack((angles, angles[:, 0] + 2 * np.pi)), axis=1)
        # Equality would admit a collinear scan stripe or the FoV boundary,
        # neither of which encloses a two-dimensional angular neighborhood.
        enclosing = np.max(gaps, axis=1) < np.pi - 1e-6
        # Strictly exclude angular interpolation spanning a hole larger than
        # the empirical dense-ray neighborhood, or extrapolating beyond FoV.
        support = (distances[:, -1] <= self.radius) & enclosing
        conservative_range = np.min(self.ranges[indices], axis=1)
        margin = self.radial_margin + conservative_range * distances[:, -1]
        excess = conservative_range - ranges - margin
        contradiction = support & (excess > 0.)
        supported, contradictions = int(support.sum()), int(contradiction.sum())
        result.update(supported=supported, contradictions=contradictions,
                      coverage=float(supported / len(q)),
                      fraction=float(contradictions / supported) if supported else None,
                      all_point_fraction=float(contradictions / len(q)),
                      excess_p95_m=float(np.quantile(excess[contradiction], .95)) if contradictions else None)
        if supported < minimum_support:
            result['unknown_reason'] = 'insufficient_angular_support'
            return result
        result['rejected'] = contradictions >= minimum_contradictions and result['fraction'] > maximum_fraction
        result['status'] = 'contradicted' if result['rejected'] else 'no_contradiction_detected'
        return result
