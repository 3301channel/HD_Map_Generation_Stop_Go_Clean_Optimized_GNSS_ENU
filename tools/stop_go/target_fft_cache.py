"""Bounded reuse of target FFTs, retaining scipy.signal.fftconvolve arithmetic.

Only public scipy.fft APIs are used. SciPy 1.8.0's real/full convolution sequence
has been inspected locally and is covered by exact regression tests. Other
versions/dtypes fall back to fftconvolve until independently verified.
"""
from collections import OrderedDict
import operator

import numpy as np
import scipy
from scipy import fft
from scipy.signal import fftconvolve


VERIFIED_SCIPY_VERSIONS = frozenset({'1.8.0'})
DEFAULT_CACHE_BYTES = 32 * 1024 * 1024


class TargetFFTCache:
    """One immutable target grid, with an LRU cap on retained spectrum bytes.

    The target copy is bounded separately by the caller's raster cell limit.
    Temporary FFT/product/output workspaces have the same dimensions as the
    reference convolution; the spectrum cap is not a total process RSS cap.
    """
    def __init__(self, target_grid, *, maximum_bytes=DEFAULT_CACHE_BYTES):
        if isinstance(maximum_bytes, bool):
            raise ValueError('FFT cache byte limit must be a nonnegative integer')
        try:
            maximum_bytes = operator.index(maximum_bytes)
        except TypeError as error:
            raise ValueError('FFT cache byte limit must be a nonnegative integer') from error
        if maximum_bytes < 0:
            raise ValueError('FFT cache byte limit must be a nonnegative integer')
        self.target = np.array(target_grid, order='C', copy=True)
        if self.target.ndim != 3:
            raise ValueError('target grid must have shape (channels, rows, columns)')
        self.target.setflags(write=False)
        self.maximum_bytes = maximum_bytes
        self._spectra = OrderedDict()
        self._bytes = 0
        self.stats = dict(calls=0, hits=0, misses=0, reference_fallbacks=0,
                          evictions=0, oversized_spectra_not_retained=0,
                          peak_retained_spectrum_bytes=0)

    def convolve(self, channel, source):
        """Exact real/full channel convolution, including singleton-axis rules."""
        target = self.target[channel]
        source = np.asarray(source)
        self.stats['calls'] += 1
        supported = (scipy.__version__ in VERIFIED_SCIPY_VERSIONS and
                     self.maximum_bytes > 0 and source.ndim == 2 and
                     target.size > 0 and source.size > 0 and
                     target.dtype in (np.dtype('float32'),np.dtype('float64')) and
                     source.dtype in (np.dtype('float32'),np.dtype('float64')))
        if not supported:
            self.stats['reference_fallbacks'] += 1
            return fftconvolve(target,source,mode='full')
        axes = tuple(i for i in range(2) if target.shape[i]!=1 and source.shape[i]!=1)
        if not axes:
            return (target*source).copy()
        shape = tuple(target.shape[i]+source.shape[i]-1 if i in axes
                      else max(target.shape[i],source.shape[i]) for i in range(2))
        padding = tuple(fft.next_fast_len(shape[i],True) for i in axes)
        key = (int(channel),target.dtype.str,source.dtype.str,axes,padding,fft.get_workers())
        spectrum = self._spectra.get(key)
        if spectrum is None:
            self.stats['misses'] += 1
            spectrum = fft.rfftn(target,padding,axes=axes)
            size = spectrum.nbytes
            if size <= self.maximum_bytes:
                while self._spectra and self._bytes+size > self.maximum_bytes:
                    _,removed = self._spectra.popitem(last=False)
                    self._bytes -= removed.nbytes
                    self.stats['evictions'] += 1
                spectrum.setflags(write=False)
                self._spectra[key] = spectrum
                self._bytes += size
                self.stats['peak_retained_spectrum_bytes'] = max(
                    self.stats['peak_retained_spectrum_bytes'],self._bytes)
            else:
                self.stats['oversized_spectra_not_retained'] += 1
        else:
            self._spectra.move_to_end(key)
            self.stats['hits'] += 1
        source_spectrum = fft.rfftn(source,padding,axes=axes)
        result = fft.irfftn(spectrum*source_spectrum,padding,axes=axes)
        return result[tuple(slice(size) for size in shape)].copy()

    def describe(self):
        return dict(self.stats,scipy_version=scipy.__version__,
                    verified_scipy_version=scipy.__version__ in VERIFIED_SCIPY_VERSIONS,
                    retained_spectra=len(self._spectra),retained_spectrum_bytes=self._bytes,
                    maximum_spectrum_bytes=self.maximum_bytes,target_snapshot_bytes=self.target.nbytes)
