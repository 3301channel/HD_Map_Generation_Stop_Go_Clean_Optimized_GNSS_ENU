"""Explicit same-frame GNSS geometry; no WGS84/CGCS2000 physical conversion.

CGCS2000 ellipsoid verified against the local PROJ EPSG:4490/4479/4480
registry: a=6378137 metres, inverse flattening=298.257222101.
"""
from __future__ import annotations

import json
import math
import numpy as np

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
SUPPORTED_DATUMS = ('WGS84', 'CGCS2000')
CGCS2000_A = 6378137.0
CGCS2000_F = 1.0 / 298.257222101
CGCS2000_E2 = CGCS2000_F * (2.0 - CGCS2000_F)


def _points(value, name):
    points = np.asarray(value, dtype=np.float64)
    if points.ndim < 1 or points.shape[-1] != 3 or not np.isfinite(points).all():
        raise ValueError(f'{name} must be finite (..., 3) coordinates')
    return points


def lla_to_ecef(lla, datum='WGS84'):
    """Same-datum geodetic degrees/degrees/ellipsoid-metres -> ECEF metres."""
    a, e2 = ellipsoid(datum)
    lla = _points(lla, 'geodetic')
    if np.any(np.abs(lla[..., 0]) > 90) or np.any(np.abs(lla[..., 1]) > 180):
        raise ValueError('latitude/longitude outside geodetic bounds')
    latitude, longitude = np.deg2rad(lla[..., 0]), np.deg2rad(lla[..., 1])
    height = lla[..., 2]
    n = a / np.sqrt(1.0 - e2 * np.sin(latitude) ** 2)
    return np.stack(((n + height) * np.cos(latitude) * np.cos(longitude),
                     (n + height) * np.cos(latitude) * np.sin(longitude),
                     (n * (1.0 - e2) + height) * np.sin(latitude)), axis=-1)


def ecef_to_lla(ecef, datum='WGS84'):
    """Same-datum ECEF -> degrees/degrees/ellipsoid-metres, including poles."""
    a, e2 = ellipsoid(datum)
    ecef = _points(ecef, 'ECEF')
    if np.any(np.linalg.norm(ecef, axis=-1) < 1.0):
        raise ValueError('geodetic coordinates are undefined near Earth centre')
    x, y, z = ecef[..., 0], ecef[..., 1], ecef[..., 2]
    horizontal = np.hypot(x, y)
    latitude = np.arctan2(z, horizontal * (1.0 - e2))
    for _ in range(12):
        n = a / np.sqrt(1.0 - e2 * np.sin(latitude) ** 2)
        latitude = np.arctan2(z + e2 * n * np.sin(latitude), horizontal)
    height = (horizontal * np.cos(latitude) + z * np.sin(latitude) -
              a * np.sqrt(1.0 - e2 * np.sin(latitude) ** 2))
    return np.stack((np.rad2deg(latitude), np.rad2deg(np.arctan2(y, x)), height), axis=-1)


def ecef_to_enu_rotation(origin_lla, datum='WGS84'):
    origin = _points(origin_lla, 'origin_lla')
    if origin.shape != (3,):
        raise ValueError('ENU origin must be one latitude/longitude/ellipsoid height')
    lla_to_ecef(origin, datum)  # Includes coordinate-bound validation.
    lat, lon = np.deg2rad(origin[:2])
    slat, clat, slon, clon = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    return np.asarray([[-slon, clon, 0.],
                       [-slat * clon, -slat * slon, clat],
                       [clat * clon, clat * slon, slat]], dtype=np.float64)


def lla_to_enu(lla, origin_lla, datum='WGS84'):
    return (lla_to_ecef(lla, datum) - lla_to_ecef(origin_lla, datum)) @ ecef_to_enu_rotation(origin_lla, datum).T


def enu_to_lla(enu, origin_lla, datum='WGS84'):
    return ecef_to_lla(_points(enu, 'ENU') @ ecef_to_enu_rotation(origin_lla, datum) +
                       lla_to_ecef(origin_lla, datum), datum)


def ellipsoid(datum):
    """Select ellipsoid geometry only; never transform between reference frames."""
    if datum == 'WGS84':
        return WGS84_A, WGS84_E2
    if datum == 'CGCS2000':
        return CGCS2000_A, CGCS2000_E2
    raise ValueError('unsupported or undeclared GNSS datum: ' + str(datum))


def datum_metadata(datum, datum_reference_epoch=None, datum_source=None):
    """Validate reference metadata. Legacy WGS84 artifacts may omit epoch/source.

    CGCS2000 requires an explicit 2000.0 reference epoch and service evidence.
    This epoch describes the frame; it is not a measurement/coordinate epoch.
    """
    a, _ = ellipsoid(datum)
    if datum_reference_epoch is not None and (
            type(datum_reference_epoch) not in (int, float) or
            not math.isfinite(datum_reference_epoch) or not 1900 <= datum_reference_epoch <= 2200):
        raise ValueError('datum_reference_epoch must be a finite decimal year or null')
    if datum_source is not None and not (
            isinstance(datum_source, str) and datum_source.strip() or
            isinstance(datum_source, dict) and datum_source):
        raise ValueError('datum_source must be a nonempty source string/object or null')
    if datum_source is not None:
        json.dumps(datum_source, allow_nan=False)
    if datum == 'CGCS2000':
        if datum_reference_epoch != 2000.0:
            raise ValueError('CGCS2000 requires explicit datum_reference_epoch=2000.0')
        if datum_source is None:
            raise ValueError('CGCS2000 requires explicit datum_source service evidence')
    return {'datum': datum, 'datum_reference_epoch': datum_reference_epoch,
            'datum_source': datum_source, 'ellipsoid': datum,
            'ellipsoid_parameters': {'semi_major_axis_m': a,
                'inverse_flattening': 298.257222101 if datum == 'CGCS2000' else 298.257223563},
            'datum_conversion_applied': False}


def validate_artifact_datum(artifact):
    metadata = datum_metadata(artifact.get('datum'), artifact.get('datum_reference_epoch'),
                              artifact.get('datum_source'))
    for key in ('ellipsoid', 'ellipsoid_parameters'):
        if key in artifact and artifact[key] != metadata[key]:
            raise ValueError('georeference ' + key + ' disagrees with declared datum')
    if artifact.get('datum_conversion_applied', False) is not False:
        raise ValueError('physical datum transformations are not supported')
    return metadata


def validate_anchor_datum(anchor, metadata):
    """Reject mixed/undeclared CGCS frames; retain single-frame WGS84 legacy input."""
    datum = metadata['datum']
    if 'datum' not in anchor:
        if datum != 'WGS84':
            raise ValueError('CGCS2000 anchor datum is undeclared')
    elif anchor['datum'] != datum:
        raise ValueError('mixed GNSS anchor datums are forbidden; no physical conversion is available')
    if metadata['datum_reference_epoch'] is not None or 'datum_reference_epoch' in anchor:
        if anchor.get('datum_reference_epoch') != metadata['datum_reference_epoch']:
            raise ValueError('GNSS anchor reference epoch differs or is undeclared')
    if 'datum_source' in anchor:
        datum_metadata(datum, anchor.get('datum_reference_epoch'), anchor['datum_source'])


def resolve_input_reference(artifact, input_datum=None, input_reference_epoch=None):
    """A selected map declares the default input frame; explicit mismatches fail."""
    metadata = validate_artifact_datum(artifact)
    if input_datum is not None and input_datum != metadata['datum']:
        raise ValueError('input datum differs from map; physical datum conversion is unsupported')
    if input_reference_epoch is not None and input_reference_epoch != metadata['datum_reference_epoch']:
        raise ValueError('input reference epoch differs from map')
    return {'datum': metadata['datum'], 'datum_reference_epoch': metadata['datum_reference_epoch'],
            'declaration': 'explicit_input' if input_datum is not None else 'selected_map_artifact'}
