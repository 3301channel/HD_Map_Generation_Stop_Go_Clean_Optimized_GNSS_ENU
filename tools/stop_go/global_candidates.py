"""Bounded, geometry-only global proposals for a mounted, approximately Z-up lidar.

Height-channel XY correlation searches the entire yaw circle and translations
supported by the measured clouds. It uses neither station order/distance nor a
vehicle pose, and is a proposal generator, never an acceptance test. Ground and
structure channels have separate quotas; yaw-sector quotas prevent a repeated
same-heading facade from suppressing every opposite-heading hypothesis.

The approximately Z-up assumption only initializes roll/pitch. Callers MUST
refine in full SE(3) and apply the same reciprocal/observability/overlap gates
as other hypotheses. Slopes, missing ground and occlusion can defeat this search.
"""

import numpy as np
from scipy.signal import fftconvolve
from target_fft_cache import TargetFFTCache, DEFAULT_CACHE_BYTES


def _raster(points, heights, voxel_size, maximum_grid_cells):
    lower = np.floor(np.min(points[:, :2], axis=0) / voxel_size)
    upper = np.floor(np.max(points[:, :2], axis=0) / voxel_size)
    shape_float = upper - lower + 1
    if not np.isfinite(shape_float).all() or np.prod(shape_float) > maximum_grid_cells:
        raise ValueError('height-yaw cloud extent exceeds the grid memory bound')
    shape = shape_float.astype(np.int64)
    indices = (np.floor(points[:, :2] / voxel_size) - lower).astype(np.int64)
    grid = np.zeros((len(heights) + 1, *shape), dtype=np.float32)
    channels = np.digitize(points[:, 2], heights)
    grid[channels, indices[:, 0], indices[:, 1]] = 1.0
    return grid, lower * voxel_size


def _distinct(candidate, selected, translation, rotation):
    for previous in selected:
        delta_yaw = abs((candidate['yaw_deg'] - previous['yaw_deg'] + 180.) % 360. - 180.)
        delta_xy = np.linalg.norm(candidate['transform'][:2, 3] - previous['transform'][:2, 3])
        if delta_yaw < rotation and delta_xy < translation:
            return False
    return True


def height_yaw_hypotheses(source_xyz, target_xyz, *, maximum_candidates=24,
                          voxel_size=.5, yaw_step_deg=5., yaw_sectors=8,
                          peaks_per_yaw=3, maximum_grid_cells=1_000_000,
                          fft_backend='cached-target', fft_cache_bytes=DEFAULT_CACHE_BYTES,
                          fft_diagnostics=None):
    """Return dictionaries with source-to-target ``transform`` and diagnostics.

    The first two thirds of the budget cover yaw sectors using all height
    channels; the remainder searches elevated structure. All heights are
    relative to each cloud's estimated lower surface (5th Z percentile).
    Inputs must share a metric unit and approximately Z-up coordinates. Finite
    rows are used, empty/undersized clouds return no hypotheses. Oversized
    rasters fail explicitly rather than allocating unbounded FFT workspaces.
    The optional cached-target FFT backend retains target spectra within each
    height mode; reference keeps the original convolution. Diagnostics are
    separate from the returned candidate dictionaries.
    ``maximum_candidates=0`` disables the generator.
    """
    if maximum_candidates < 0 or int(maximum_candidates) != maximum_candidates:
        raise ValueError('maximum_candidates must be a nonnegative integer')
    if not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError('voxel_size must be positive')
    if not np.isfinite(yaw_step_deg) or yaw_step_deg < 1. or yaw_step_deg > 45.:
        raise ValueError('yaw_step_deg must be between 1 and 45 degrees')
    if yaw_sectors < 1 or int(yaw_sectors) != yaw_sectors:
        raise ValueError('yaw_sectors must be a positive integer')
    if peaks_per_yaw < 1 or int(peaks_per_yaw) != peaks_per_yaw:
        raise ValueError('peaks_per_yaw must be a positive integer')
    if maximum_grid_cells < 1:
        raise ValueError('maximum_grid_cells must be positive')
    if fft_backend not in ('reference','cached-target'):
        raise ValueError('fft_backend must be reference or cached-target')
    if maximum_candidates == 0:
        return []
    clouds = []
    floors = []
    for value in (source_xyz, target_xyz):
        value = np.asarray(value, dtype=float)
        if value.ndim != 2 or value.shape[1] != 3:
            raise ValueError('point coordinates must have shape (N, 3)')
        value = value[np.isfinite(value).all(axis=1)]
        if len(value) < 30:
            return []
        floor = float(np.quantile(value[:, 2], .05))
        normalized = value.copy()
        normalized[:, 2] -= floor
        clouds.append(normalized)
        floors.append(floor)
    source, target = clouds
    separation = max(2.5, 4 * voxel_size)
    angular_separation = max(15., 2 * yaw_step_deg)
    pools = {}
    for mode, heights in (('all_heights', (.4, 2., 4.5)),
                          ('elevated_structure', (1.3, 3., 5.5))):
        source_used = source if mode == 'all_heights' else source[source[:, 2] > .4]
        target_used = target if mode == 'all_heights' else target[target[:, 2] > .4]
        if min(len(source_used), len(target_used)) < 30:
            pools[mode] = []
            continue
        target_grid, target_origin = _raster(target_used, heights, voxel_size, maximum_grid_cells)
        target_fft = (TargetFFTCache(target_grid,maximum_bytes=fft_cache_bytes)
                      if fft_backend=='cached-target' else None)
        proposals = []
        for yaw in np.arange(0., 360., yaw_step_deg):
            radians = np.radians(yaw)
            c, s = np.cos(radians), np.sin(radians)
            rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
            source_grid, source_origin = _raster(source_used @ rotation.T, heights,
                                                  voxel_size, maximum_grid_cells)
            correlation = sum(
                fftconvolve(target_grid[channel],source_grid[channel,::-1,::-1],mode='full')
                if target_fft is None else target_fft.convolve(channel,source_grid[channel,::-1,::-1])
                for channel in range(len(heights)+1))
            for _ in range(peaks_per_yaw):
                peak = np.array(np.unravel_index(np.argmax(correlation), correlation.shape))
                score = float(correlation[tuple(peak)])
                if score <= 0.:
                    break
                shift = peak - (np.array(source_grid.shape[1:]) - 1)
                transform = np.eye(4)
                transform[:3, :3] = rotation
                transform[:2, 3] = target_origin - source_origin + voxel_size * shift
                transform[2, 3] = floors[1] - floors[0]
                proposals.append({'transform': transform, 'hypothesis': 'height_yaw_correlation',
                                  'proposal_type': mode, 'proposal_score': score,
                                  'yaw_deg': float(yaw), 'proposal_only': True})
                radius = max(1, int(np.ceil(2. / voxel_size)))
                low = np.maximum(peak - radius, 0)
                high = np.minimum(peak + radius + 1, correlation.shape)
                correlation[low[0]:high[0], low[1]:high[1]] = -1.
        if fft_diagnostics is not None:
            fft_diagnostics[mode] = target_fft.describe() if target_fft is not None else {'backend':'reference'}
        pools[mode] = sorted(proposals, key=lambda item: (-item['proposal_score'], item['yaw_deg']))
    selected = []
    ground_budget = min(maximum_candidates, max(yaw_sectors, maximum_candidates * 2 // 3))
    sector_width = 360. / yaw_sectors
    sector_pools = [[item for item in pools['all_heights']
                     if int((item['yaw_deg'] + sector_width / 2.) // sector_width) % yaw_sectors == sector]
                    for sector in range(yaw_sectors)]
    # Round-robin quotas cover all headings before taking a second mode in one.
    while len(selected) < ground_budget:
        before = len(selected)
        for pool in sector_pools:
            candidate = next((item for item in pool if _distinct(
                item, selected, separation, angular_separation)), None)
            if candidate is not None:
                selected.append(candidate)
            if len(selected) >= ground_budget:
                break
        if len(selected) == before:
            break
    for candidate in pools['elevated_structure'] + pools['all_heights']:
        if len(selected) >= maximum_candidates:
            break
        if _distinct(candidate, selected, separation, angular_separation):
            selected.append(candidate)
    return selected
