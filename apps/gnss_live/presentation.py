"""ROS-free presentation of a fixed GNSS antenna and a bounded map trajectory.

The existing FixedPositionTracker remains the position admission authority.
This module neither estimates a vehicle centre/heading nor publishes a TF.
All arrival times are monotonic seconds; wall_ns is the host receipt clock.
"""
from __future__ import annotations

from collections import deque
import json
import math
from numbers import Real
from pathlib import Path
import sys

_TOOLS = Path(__file__).resolve().parents[2] / 'tools' / 'stop_go'
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))
from gnss_map_marker import FixedPositionTracker


class AntennaPresentation:
    """State machine whose on_fix/on_quality/tick methods return snapshots.

    A snapshot's ``position`` is current only in FIXED. ``last_valid_position``
    is historical and remains available for explicitly stale status text.
    ``line_list`` contains independent endpoint pairs, suitable for LINE_LIST.
    ``trajectory_revision`` changes only when the stored trajectory changes.
    NO_FIX includes valid standalone/DGPS observations that are not RTK fixed;
    ``reason`` and ``quality`` preserve that distinction.
    """

    def __init__(self, converter, stale_seconds=3.0, minimum_spacing_m=0.2,
                 maximum_points=10000, jump_threshold_m=None):
        if not callable(converter):
            raise ValueError('converter must be callable')
        if (isinstance(minimum_spacing_m, bool) or not isinstance(minimum_spacing_m, Real)
                or not math.isfinite(minimum_spacing_m) or minimum_spacing_m < 0):
            raise ValueError('minimum_spacing_m must be finite and nonnegative')
        if type(maximum_points) is not int or not 1 <= maximum_points <= 10000:
            raise ValueError('maximum_points must be an integer in 1..10000')
        if jump_threshold_m is not None and (
                isinstance(jump_threshold_m, bool) or not isinstance(jump_threshold_m, Real)
                or not math.isfinite(jump_threshold_m) or jump_threshold_m <= 0):
            raise ValueError('jump_threshold_m must be finite and positive or None')
        if isinstance(stale_seconds, bool):
            raise ValueError('stale_seconds must be finite and positive')
        self.tracker = FixedPositionTracker(stale_seconds=stale_seconds)
        self.converter = converter
        self.stale_seconds = self.tracker.stale_seconds
        self.minimum_spacing_m = float(minimum_spacing_m)
        self.jump_threshold_m = jump_threshold_m
        self._points = deque(maxlen=maximum_points)
        self._segment_id = 0
        self._break_before_next = True
        self._revision = 0
        self._state, self._reason = 'WAITING', 'waiting_for_pair'
        self._position = self._position_stamp = None
        self._last_valid_position = self._last_valid_stamp = self._last_valid_at = None
        self._last_valid_observed_at = self._last_valid_observed_age = None
        self._quality = None
        self._latest_seen_stamp = self._rejected_through_stamp = -1
        self._last_now = self._last_wall_ns = None
        self._last_message_at = self._pending_since = None

    def _clear_current(self, state, reason):
        self._state, self._reason = state, reason
        self._position = self._position_stamp = None
        self._break_before_next = True
        self._pending_since = None

    def _invalid(self, now, wall_ns, reason):
        self.tracker.invalidate(now, wall_ns)
        # An untrusted future stamp cannot poison the ordering watermark.
        self._latest_seen_stamp = max(self._latest_seen_stamp, wall_ns)
        self._rejected_through_stamp = max(self._rejected_through_stamp, wall_ns)
        self._clear_current('INVALID', reason)

    def _valid_age(self, now, wall_ns=None):
        if self._last_valid_at is None:
            return None
        if wall_ns is None:
            receipt_age = (self._last_wall_ns-self._last_valid_stamp)/1e9 + max(0., now-self._last_now)
        else:
            receipt_age = (wall_ns-self._last_valid_stamp)/1e9
        # Preserve the age already known when the pair arrived, even if the
        # host wall clock subsequently steps backwards.
        monotonic_sample_age = self._last_valid_observed_age + max(0., now-self._last_valid_observed_at)
        return max(0., now-self._last_valid_at, receipt_age, monotonic_sample_age)

    def _expire(self, now, wall_ns):
        event = self.tracker.expire(now)
        if event is not None:
            self._clear_current('STALE', 'pair_timeout')
        elif self._position is not None and self._valid_age(now, wall_ns) >= self.stale_seconds:
            self.tracker._delete()
            self._clear_current('STALE', 'receipt_timeout')
        elif self._pending_since is not None and now-self._pending_since >= self.stale_seconds:
            self._clear_current('STALE', 'pair_timeout')
        elif self._last_message_at is not None and now-self._last_message_at >= self.stale_seconds:
            self._clear_current('STALE', 'message_timeout')

    def _begin(self, now, wall_ns):
        valid_now = isinstance(now, Real) and not isinstance(now, bool) and math.isfinite(now)
        if not valid_now or type(wall_ns) is not int or wall_ns <= 0:
            self._invalid(self._last_now or 0., self._last_wall_ns or 1, 'invalid_clock')
            return False
        now = float(now)
        if self._last_now is not None and now < self._last_now:
            return False
        if self._last_now is not None:
            wall_elapsed = (wall_ns-self._last_wall_ns)/1e9
            if wall_elapsed < now-self._last_now - .1:
                self._last_now, self._last_wall_ns = now, wall_ns
                self._invalid(now, wall_ns, 'wall_clock_reversed')
                return False
        self._last_now, self._last_wall_ns = now, wall_ns
        # This must precede every callback, not merely the periodic timer: a
        # recovered pair must never bridge a gap while a timer was delayed.
        self._expire(now, wall_ns)
        return True

    def _fresh_input(self, stamp, now, wall_ns):
        fresh = self.tracker._fresh_stamp(stamp, wall_ns)
        if self.tracker._stamp(stamp) and (stamp < self._latest_seen_stamp or
                (not fresh and stamp <= self._latest_seen_stamp)):
            return False
        if not fresh:
            self._last_message_at = now
            self._invalid(now, wall_ns, 'invalid_stamp')
            return False
        self._latest_seen_stamp = max(self._latest_seen_stamp, stamp)
        return True

    @staticmethod
    def _valid_fix(fix):
        llh = fix.get('llh')
        try:
            return (isinstance(llh, (list, tuple)) and len(llh) == 3
                    and all(type(v) in (int, float) and math.isfinite(v) for v in llh)
                    and -90 <= llh[0] <= 90 and -180 <= llh[1] <= 180
                    and type(fix.get('status')) is int and fix['status'] >= 0
                    and isinstance(fix.get('frame_id'), str) and bool(fix['frame_id']))
        except (ValueError, TypeError, OverflowError):
            return False

    @staticmethod
    def _quality_state(value):
        flags = ('valid', 'rtk_fixed', 'stale', 'checksum_valid', 'syntax_valid', 'driver_accepted')
        if (any(type(value.get(k)) is not bool for k in flags)
                or type(value.get('gga_quality')) is not int or not 0 <= value['gga_quality'] <= 8
                or not isinstance(value.get('frame_id'), str) or not value['frame_id']):
            return 'INVALID', 'invalid_quality'
        if not value['checksum_valid'] or not value['syntax_valid']:
            return 'INVALID', 'quality_integrity_failed'
        if value['stale']:
            return 'STALE', 'quality_stale'
        code = value['gga_quality']
        if value['rtk_fixed'] != (code == 4):
            return 'INVALID', 'inconsistent_quality'
        if code == 0:
            return 'NO_FIX', 'no_fix'
        if not value['valid'] or not value['driver_accepted']:
            return 'INVALID', 'quality_rejected'
        if code == 5:
            return 'FLOAT', 'rtk_float'
        if code != 4:
            return 'NO_FIX', 'not_rtk_fixed'
        return 'FIXED', 'fixed_quality_waiting_for_pair'

    def _consume(self, event, now, wall_ns):
        if event is None:
            return
        if event['action'] == 'delete':
            self._invalid(now, wall_ns, 'pair_rejected')
            return
        admitted_age = max(0., now-self.tracker.last_pair_arrival, (wall_ns-event['stamp_ns'])/1e9)
        if admitted_age >= self.stale_seconds:
            self.tracker._delete()
            self._clear_current('STALE', 'receipt_timeout')
            return
        try:
            raw = list(self.converter(list(event['llh'])))
            if (len(raw) != 3 or any(isinstance(v, bool) or not isinstance(v, Real) for v in raw)):
                raise ValueError('invalid map coordinates')
            point = [float(v) for v in raw]
            if not all(math.isfinite(v) for v in point):
                raise ValueError('nonfinite map coordinates')
        except Exception:
            self._invalid(now, wall_ns, 'conversion_failed')
            return
        if self._last_valid_stamp is not None and event['stamp_ns']-self._last_valid_stamp > self.stale_seconds*1e9:
            self._break_before_next = True
        if (self.jump_threshold_m is not None and self._last_valid_position is not None
                and math.dist(self._last_valid_position, point) > self.jump_threshold_m):
            self._break_before_next = True
        if self._break_before_next or not self._points:
            self._segment_id += 1
            self._points.append((self._segment_id, point))
            self._revision += 1
            self._break_before_next = False
        elif math.dist(self._points[-1][1], point) >= self.minimum_spacing_m:
            self._points.append((self._segment_id, point))
            self._revision += 1
        self._position = point
        self._position_stamp = self._last_valid_stamp = event['stamp_ns']
        self._last_valid_position = point
        self._last_valid_at = self.tracker.last_pair_arrival
        self._last_valid_observed_at, self._last_valid_observed_age = now, admitted_age
        self._state, self._reason = 'FIXED', 'fixed_pair'
        self._pending_since = None

    def on_fix(self, fix, now, wall_ns):
        if not self._begin(now, wall_ns):
            return self.snapshot(self._last_now or 0.)
        stamp = fix.get('stamp_ns') if isinstance(fix, dict) else None
        # Match the original tracker's duplicate-fix behavior before validating
        # payloads, so an old malformed retransmission cannot erase a new fix.
        if self.tracker._stamp(stamp) and stamp <= self.tracker.last_emitted_ns:
            return self.snapshot(now)
        if not self._fresh_input(stamp, now, wall_ns):
            return self.snapshot(now)
        if stamp <= self._rejected_through_stamp:
            return self.snapshot(now)
        self._last_message_at = now
        if not self._valid_fix(fix):
            self._invalid(now, wall_ns, 'invalid_fix')
            return self.snapshot(now)
        counterpart = self.tracker.qualities.get(stamp)
        if counterpart is not None and counterpart[0].get('frame_id') != fix['frame_id']:
            self._invalid(now, wall_ns, 'frame_mismatch')
            return self.snapshot(now)
        event = self.tracker.add_fix(dict(fix, llh=list(fix['llh'])), now, wall_ns)
        if event is None and self._position is None and self._pending_since is None:
            self._pending_since = now
        # A mismatched frame invalidates internally, possibly without a delete
        # event when this model has not displayed a point yet.
        if event is None and self.tracker.latest_quality_ns > stamp:
            self._invalid(now, wall_ns, 'pair_rejected')
        else:
            self._consume(event, now, wall_ns)
        return self.snapshot(now)

    def on_quality(self, value, now, wall_ns):
        if not self._begin(now, wall_ns):
            return self.snapshot(self._last_now or 0.)
        stamp = value.get('receipt_ns') if isinstance(value, dict) else None
        if not self._fresh_input(stamp, now, wall_ns):
            return self.snapshot(now)
        try:
            quality = json.loads(json.dumps(value, allow_nan=False))
        except (TypeError, ValueError):
            self._invalid(now, wall_ns, 'invalid_quality')
            return self.snapshot(now)
        state, reason = self._quality_state(quality)
        if state == 'FIXED' and stamp <= self._rejected_through_stamp:
            return self.snapshot(now)
        self._quality = quality
        self._last_message_at = now
        if state == 'INVALID':
            self._invalid(now, wall_ns, reason)
            return self.snapshot(now)
        counterpart = self.tracker.fixes.get(stamp)
        if state == 'FIXED' and counterpart is not None and counterpart[0]['frame_id'] != quality['frame_id']:
            self._invalid(now, wall_ns, 'frame_mismatch')
            return self.snapshot(now)
        event = self.tracker.add_quality(quality, now, wall_ns)
        if state != 'FIXED':
            self._rejected_through_stamp = max(self._rejected_through_stamp, stamp)
            self._clear_current(state, reason)
            return self.snapshot(now)
        if event is None and self.tracker.latest_quality_ns > stamp:
            self._invalid(now, wall_ns, 'pair_rejected')
        elif event is not None:
            self._consume(event, now, wall_ns)
        elif self._position is None:
            if self._state != 'STALE':
                self._state, self._reason = 'WAITING', 'waiting_for_pair'
            if self._pending_since is None:
                self._pending_since = now
        return self.snapshot(now)

    def tick(self, now, wall_ns):
        self._begin(now, wall_ns)
        return self.snapshot(self._last_now or 0.)

    def snapshot(self, now):
        if isinstance(now, bool) or not isinstance(now, Real) or not math.isfinite(now):
            raise ValueError('snapshot now must be finite monotonic seconds')
        lines = []
        previous = None
        segments = set()
        for segment, point in self._points:
            segments.add(segment)
            if previous is not None and previous[0] == segment:
                lines.extend([list(previous[1]), list(point)])
            previous = (segment, point)
        return dict(state=self._state, reason=self._reason, frame_id='map', coordinate_role='GNSS antenna',
                    position=list(self._position) if self._position is not None else None,
                    position_stamp_ns=self._position_stamp,
                    last_valid_position=list(self._last_valid_position) if self._last_valid_position is not None else None,
                    last_valid_stamp_ns=self._last_valid_stamp,
                    last_valid_age_s=self._valid_age(float(now)),
                    quality=json.loads(json.dumps(self._quality)) if self._quality is not None else None,
                    line_list=lines, trajectory_point_count=len(self._points), segment_count=len(segments),
                    trajectory_revision=self._revision)
