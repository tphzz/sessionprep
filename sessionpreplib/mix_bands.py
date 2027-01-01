"""8-band mastering mix-frequency definitions and 48 dB/oct LR8 crossover filterbank.

Provides eight mastering mix-frequency subdivisions (SUB through UPPER TREBLE)
and an all-pass-compensated 48 dB/oct Linkwitz-Riley (LR8) monitoring filterbank
for live solo/mute inspection during playback. Monitoring-only: never alters
rendered or exported audio.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True, slots=True)
class MixBandSpec:
    """Immutable metadata for one monitoring mix-frequency band."""

    index: int
    name: str
    short_name: str
    low_hz: float
    high_hz: float
    range_label: str
    accent_hex: str


MIX_BANDS: tuple[MixBandSpec, ...] = (
    MixBandSpec(0, "SUB", "SUB", 0.0, 60.0, "<60", "#E27166"),
    MixBandSpec(1, "BASS", "BASS", 60.0, 125.0, "60–125", "#E8924A"),
    MixBandSpec(2, "UPPER BASS", "UP BASS", 125.0, 250.0, "125–250", "#D8CB5B"),
    MixBandSpec(3, "LOW MIDS", "LO MIDS", 250.0, 500.0, "250–500", "#7FCF7A"),
    MixBandSpec(4, "MIDS", "MIDS", 500.0, 2000.0, "500–2k", "#6FD3E0"),
    MixBandSpec(5, "UPPER MIDS", "UP MIDS", 2000.0, 4000.0, "2–4k", "#6F9CF0"),
    MixBandSpec(6, "TREBLE", "TREBLE", 4000.0, 8000.0, "4–8k", "#A98BEF"),
    MixBandSpec(7, "UPPER TREBLE", "UP TRBL", 8000.0, math.inf, ">8k", "#E383C4"),
)

MIX_BAND_COUNT: int = len(MIX_BANDS)
MIX_BAND_CROSSOVERS: tuple[float, ...] = (60.0, 125.0, 250.0, 500.0, 2000.0, 4000.0, 8000.0)
ALL_BANDS_MASK: int = (1 << MIX_BAND_COUNT) - 1

_MAX_INPUT_ABS: float = 100.0  # +40 dBFS safety clamp into IIR state
_ZI_FLUSH_THRESHOLD: float = 1e-30
_RAMP_SEC: float = 0.020  # 20 ms C2-smooth Blackman S-curve
_MAX_WARMUP_SEC: float = 0.300
_PRE_WARMUP_PERIODS: float = 7.0   # ~117 ms @ 60 Hz -> < -100 dBFS off-thread pre-start residual
_LIVE_WARMUP_PERIODS: float = 4.0  # ~66.7 ms @ 60 Hz -> bounded 1x live parallel warm-up


@dataclass(frozen=True, slots=True)
class MixBandState:
    """Bitmask state of 8-band Solo and Mute toggles (Mute overrides Solo)."""

    solo_mask: int = 0
    mute_mask: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "solo_mask", int(self.solo_mask) & ALL_BANDS_MASK)
        object.__setattr__(self, "mute_mask", int(self.mute_mask) & ALL_BANDS_MASK)

    @property
    def audible_mask(self) -> int:
        base = self.solo_mask if self.solo_mask else ALL_BANDS_MASK
        return base & (~self.mute_mask & ALL_BANDS_MASK)

    @property
    def is_neutral(self) -> bool:
        """True when all 8 bands are audible (eligible for bit-exact bypass)."""
        return self.audible_mask == ALL_BANDS_MASK

    @property
    def has_override(self) -> bool:
        """True when any Solo or Mute toggle is engaged."""
        return (self.solo_mask | self.mute_mask) != 0

    def is_solo(self, index: int) -> bool:
        return bool(self.solo_mask & (1 << index))

    def is_muted(self, index: int) -> bool:
        return bool(self.mute_mask & (1 << index))

    def is_audible(self, index: int) -> bool:
        return bool(self.audible_mask & (1 << index))

    def toggle_solo(self, index: int) -> MixBandState:
        if not 0 <= index < MIX_BAND_COUNT:
            return self
        return MixBandState(self.solo_mask ^ (1 << index), self.mute_mask)

    def toggle_mute(self, index: int) -> MixBandState:
        if not 0 <= index < MIX_BAND_COUNT:
            return self
        return MixBandState(self.solo_mask, self.mute_mask ^ (1 << index))

    @staticmethod
    def reset() -> MixBandState:
        return MixBandState()

    def band_gains(self) -> tuple[float, ...]:
        mask = self.audible_mask
        return tuple(1.0 if (mask & (1 << i)) else 0.0 for i in range(MIX_BAND_COUNT))

    def summary_text(self) -> str:
        """Human-readable active monitoring summary for the transport status pill."""
        if not self.has_override:
            return ""
        if self.audible_mask == 0:
            return "All bands muted"
        if self.solo_mask:
            solo_names = [b.short_name for b in MIX_BANDS if self.is_solo(b.index) and not self.is_muted(b.index)]
            muted_solo = [b.short_name for b in MIX_BANDS if self.is_solo(b.index) and self.is_muted(b.index)]
            parts = [f"Solo: {', '.join(solo_names)}"] if solo_names else []
            if muted_solo:
                parts.append(f"Muted: {', '.join(muted_solo)}")
            return " · ".join(parts) if parts else "All bands muted"
        muted_names = [b.short_name for b in MIX_BANDS if self.is_muted(b.index)]
        return f"Muted: {', '.join(muted_names)}"

    def compact_badge(self) -> str:
        """Compact count token (e.g. ``'2S'``, ``'1M'``, ``'2S·1M'``) for narrow viewports."""
        solo_n = self.solo_mask.bit_count()
        mute_n = self.mute_mask.bit_count()
        parts: list[str] = []
        if solo_n:
            parts.append(f"{solo_n}S")
        if mute_n:
            parts.append(f"{mute_n}M")
        return "\u00b7".join(parts)


NEUTRAL_MIX_BANDS = MixBandState()


def overlapping_mix_bands(freq_min_hz: float, freq_max_hz: float) -> tuple[MixBandSpec, ...]:
    """Return all mix bands overlapping ``[freq_min_hz, freq_max_hz)`` (or point ``lo == hi``)."""
    lo = max(0.0, float(freq_min_hz))
    hi = max(lo, float(freq_max_hz))
    matched: list[MixBandSpec] = []
    for band in MIX_BANDS:
        if lo < hi:
            if band.low_hz < hi and lo < band.high_hz:
                matched.append(band)
        elif band.low_hz <= lo < band.high_hz:
            matched.append(band)
    return tuple(matched)


@lru_cache(maxsize=1)
def _get_sosfilt_inplace():
    """Return an in-place ``(sos, x_ch_n, zi_ch_sec_2)`` kernel with public fallback."""
    import numpy as np

    try:
        from scipy.signal._sosfilt import _sosfilt as c_sosfilt

        # Smoke-verify Cython kernel signature once off the audio thread.
        test_sos = np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        test_x = np.zeros((1, 2), dtype=np.float64)
        test_zi = np.zeros((1, 1, 2), dtype=np.float64)
        c_sosfilt(test_sos, test_x, test_zi)
        return c_sosfilt
    except Exception:
        from scipy.signal import sosfilt

        def _fallback(sos: np.ndarray, x: np.ndarray, zi: np.ndarray) -> None:
            zi_t = np.ascontiguousarray(np.swapaxes(zi, 0, 1))
            y, zf = sosfilt(sos, x, axis=-1, zi=zi_t)
            np.copyto(x, y)
            np.copyto(zi, np.swapaxes(zf, 0, 1))

        return _fallback


def prepare_mix_band_coeffs(sample_rate: float) -> None:
    """Pre-compute LR8 crossover SOS tables and warm SciPy imports off the audio thread."""
    if math.isfinite(sample_rate) and sample_rate > 0.0:
        _design_lr8_ladder(float(sample_rate))
        _get_sosfilt_inplace()


@lru_cache(maxsize=16)
def _blackman_ramp(sample_rate: float, duration_sec: float) -> np.ndarray:
    """Unit C2-continuous Blackman-integrated S-curve ramp."""
    import numpy as np

    length = max(2, round(duration_sec * sample_rate))
    t = np.linspace(0.0, 1.0, length, dtype=np.float64)
    phase = (2.0 * np.pi) * t
    curve = t - (0.5 * np.sin(phase) - 0.04 * np.sin(2.0 * phase)) / (0.42 * 2.0 * np.pi)
    curve[0], curve[-1] = 0.0, 1.0
    curve.setflags(write=False)
    return curve


def _active_stage_count(sample_rate: float) -> int:
    max_fc = 0.45 * sample_rate
    return sum(1 for fc in MIX_BAND_CROSSOVERS if fc < max_fc)


def _butter4_matched_allpass(bw4_sos: np.ndarray) -> np.ndarray:
    """Build exact 4th-order digital all-pass matching ``H_LP_LR8 + H_HP_LR8``.

    For each 2nd-order Butterworth section ``[b0, b1, b2, 1, a1, a2]``, the
    reciprocal polynomial section ``[a2, a1, 1, 1, a1, a2]`` has unity magnitude
    everywhere and matches the phase of ``LR8_LP + LR8_HP`` to machine precision.
    """
    import numpy as np

    ap = np.empty_like(bw4_sos, dtype=np.float64)
    ap[:, 0] = bw4_sos[:, 5]
    ap[:, 1] = bw4_sos[:, 4]
    ap[:, 2] = 1.0
    ap[:, 3] = 1.0
    ap[:, 4] = bw4_sos[:, 4]
    ap[:, 5] = bw4_sos[:, 5]
    return ap


@lru_cache(maxsize=16)
def _design_lr8_ladder(
    sample_rate: float,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]:
    """Design all active LR8 split stages ``(lp_sos, hp_sos, ap_sos)`` for *sample_rate*."""
    import numpy as np
    from scipy.signal import butter

    nyquist = 0.5 * sample_rate
    max_fc = 0.45 * sample_rate
    stages: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for fc in MIX_BAND_CROSSOVERS:
        if fc >= max_fc:
            break
        wn = fc / nyquist
        bw_lp = np.asarray(butter(4, wn, btype="lowpass", output="sos"), dtype=np.float64)
        bw_hp = np.asarray(butter(4, wn, btype="highpass", output="sos"), dtype=np.float64)
        lp_lr8 = np.ascontiguousarray(np.vstack((bw_lp, bw_lp)))
        hp_lr8 = np.ascontiguousarray(np.vstack((bw_hp, bw_hp)))
        ap = np.ascontiguousarray(_butter4_matched_allpass(bw_lp))
        stages.append((lp_lr8, hp_lr8, ap))
    return tuple(stages)


class _StepSmoother:
    """Superposed C2-smooth step response for click-free gain transitions."""

    def __init__(self, curve: np.ndarray, initial: float = 0.0) -> None:
        import numpy as np

        self._np = np
        self._curve = curve
        self._len = len(curve)
        self._buf = np.full(self._len, float(initial), dtype=np.float64)
        self._next = np.empty(self._len, dtype=np.float64)
        self._offset = self._len
        self.target = float(initial)
        self.value = float(initial)

    @property
    def active(self) -> bool:
        return self._offset < self._len

    @property
    def remaining(self) -> int:
        return (self._len - self._offset) if self._offset < self._len else 0

    def snap(self, value: float) -> None:
        val = float(value)
        self._buf.fill(val)
        self._offset = self._len
        self.target = val
        self.value = val

    def set_target(self, target: float) -> None:
        np = self._np
        new_target = float(target)
        delta = new_target - self.target
        if delta == 0.0:
            return
        rem = self._len - self._offset
        if rem > 0:
            self._next[:rem] = self._buf[self._offset:]
        self._next[rem:] = self.target
        if delta == 1.0:
            np.add(self._next, self._curve, out=self._next)
        elif delta == -1.0:
            np.subtract(self._next, self._curve, out=self._next)
        else:
            np.multiply(self._curve, delta, out=self._buf)
            np.add(self._next, self._buf, out=self._next)
        self._buf, self._next = self._next, self._buf
        self._offset = 0
        self.target = new_target

    def fill(self, out: np.ndarray, count: int) -> None:
        if self._offset >= self._len:
            out[:count].fill(self.target)
            self.value = self.target
            return
        take = min(count, self._len - self._offset)
        out[:take] = self._buf[self._offset : self._offset + take]
        self._offset += take
        if take < count:
            out[take:count].fill(self.target)
        self.value = float(out[count - 1])


class MixBandFilterbank:
    """All-pass-compensated 48 dB/oct LR8 8-band real-time monitoring filterbank.

    Accuracy & signal budget:
    - All-bands sum flatness: <= +/-0.05 dB (measured ~1e-10 dB across 8..384 kHz).
    - Active group delay at 1 kHz: ~1.62 ms (44.1/48 kHz) to ~1.64 ms (96/192 kHz).
    - Bilinear 8 kHz LP cramping (44.1/48 kHz): steeper stopband above 12 kHz
      (-10..-66 dB relative to analog prototype; HP stays within +0.25 dB).
    - Neutral <-> Active transition: bounded 1x live parallel warm-up (~66.7 ms at
      60 Hz, zero callback CPU spike) followed by 20 ms C2 Blackman S-curve; dry/AP
      crossfade can momentarily dip untouched mid/high bands up to ~18 dB during
      the 20 ms ramp before settling flat.
    - Worst-case transient overshoot: up to +5.7 dBFS on 0 dBFS square waves due to
      LR8 Gibbs/all-pass phase dispersion (bounded by device limiter/clipper downstream).
    - Per-(channel, section) coupled ``zi`` subnormal flush (< 1e-30) and +40 dBFS /
      non-finite input guard; coefficients designed off the audio thread in ``__init__``.
    """

    def __init__(
        self,
        sample_rate: float,
        channels: int,
        state: MixBandState = NEUTRAL_MIX_BANDS,
        *,
        max_chunk: int = 256,
    ) -> None:
        if not math.isfinite(sample_rate) or sample_rate <= 0.0:
            raise ValueError(f"sample_rate must be positive and finite, got {sample_rate!r}.")
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels!r}.")
        import numpy as np

        self._np = np
        self.sample_rate = float(sample_rate)
        self.channels = int(channels)
        self._max_chunk = max(16, int(max_chunk))
        self._num_stages = _active_stage_count(self.sample_rate)
        self._stages = _design_lr8_ladder(self.sample_rate)
        self._sosfilt = _get_sosfilt_inplace()
        self._curve = _blackman_ramp(self.sample_rate, _RAMP_SEC)

        min_fc = MIX_BAND_CROSSOVERS[0] if self._num_stages > 0 else 60.0
        self._pre_warmup_samples = (
            min(round(_MAX_WARMUP_SEC * self.sample_rate), round(_PRE_WARMUP_PERIODS * self.sample_rate / min_fc))
            if self._num_stages > 0
            else 0
        )
        self._live_warmup_samples = (
            min(round(_MAX_WARMUP_SEC * self.sample_rate), round(_LIVE_WARMUP_PERIODS * self.sample_rate / min_fc))
            if self._num_stages > 0
            else 0
        )
        self._init_scratch_buffers()

        self._state = state
        initial_wet = 0.0 if state.is_neutral else 1.0
        self._wet = _StepSmoother(self._curve, initial=initial_wet)
        gains = state.band_gains()
        self._band_smoothers = [_StepSmoother(self._curve, initial=gains[i]) for i in range(MIX_BAND_COUNT)]
        self._filter_active = not state.is_neutral
        self._warmup_remaining = 0

    def _init_scratch_buffers(self) -> None:
        np = self._np
        ch = self.channels
        self._lp_zi = [np.zeros((ch, 4, 2), dtype=np.float64) for _ in range(self._num_stages)]
        self._hp_zi = [np.zeros((ch, 4, 2), dtype=np.float64) for _ in range(self._num_stages)]
        self._ap_zi = [np.zeros((ch, 2, 2), dtype=np.float64) for _ in range(max(0, self._num_stages - 1))]

        # Zero-alloc scratch for per-(channel, section) coupled denormal flush.
        self._zi_abs4 = np.empty((ch, 4, 2), dtype=np.float64)
        self._zi_abs4_0 = self._zi_abs4[:, :, 0]
        self._zi_abs4_1 = self._zi_abs4[:, :, 1]
        self._zi_m4a = np.empty((ch, 4), dtype=bool)
        self._zi_m4b = np.empty((ch, 4), dtype=bool)
        self._zi_m4_3d = self._zi_m4a[:, :, np.newaxis]
        self._zi_abs2 = np.empty((ch, 2, 2), dtype=np.float64)
        self._zi_abs2_0 = self._zi_abs2[:, :, 0]
        self._zi_abs2_1 = self._zi_abs2[:, :, 1]
        self._zi_m2a = np.empty((ch, 2), dtype=bool)
        self._zi_m2b = np.empty((ch, 2), dtype=bool)
        self._zi_m2_3d = self._zi_m2a[:, :, np.newaxis]

        flat_len = ch * self._max_chunk
        self._clean = np.empty((self._max_chunk, ch), dtype=np.float64)
        self._rest_flat = np.empty(flat_len, dtype=np.float64)
        self._high_flat = np.empty(flat_len, dtype=np.float64)
        self._sum_flat = np.empty(flat_len, dtype=np.float64)
        self._gain_vec = np.empty(self._max_chunk, dtype=np.float64)
        self._wet_vec = np.empty(self._max_chunk, dtype=np.float64)
        self._invalid = np.empty((self._max_chunk, ch), dtype=bool)

    @property
    def state(self) -> MixBandState:
        return self._state

    @property
    def warmup_samples(self) -> int:
        return self._pre_warmup_samples

    def reset_states(self) -> None:
        """Zero all internal IIR filter states and pending live warm-up."""
        self._zero_filter_zi()
        self._warmup_remaining = 0

    def _zero_filter_zi(self) -> None:
        for zi in self._lp_zi:
            zi.fill(0.0)
        for zi in self._hp_zi:
            zi.fill(0.0)
        for zi in self._ap_zi:
            zi.fill(0.0)

    def _sanitize_into(self, src: np.ndarray, dst: np.ndarray) -> None:
        np = self._np
        n = src.shape[0]
        target = dst[:n]
        np.copyto(target, src)
        inv = self._invalid[:n]
        np.isfinite(target, out=inv)
        np.logical_not(inv, out=inv)
        np.copyto(target, 0.0, where=inv)
        np.maximum(target, -_MAX_INPUT_ABS, out=target)
        np.minimum(target, _MAX_INPUT_ABS, out=target)

    def prime_history(self, pre_audio: np.ndarray, *, warmup: bool = True) -> None:
        """Warm up LR8 states off the audio thread using audio preceding playback start."""
        if not warmup or not self._filter_active or pre_audio.size == 0 or self._num_stages == 0:
            return
        np = self._np
        arr = np.asarray(pre_audio, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        if arr.shape[1] != self.channels:
            return
        tail = arr[-self._pre_warmup_samples:] if self._pre_warmup_samples > 0 else arr
        gains = self._state.band_gains()
        pos = 0
        total = tail.shape[0]
        while pos < total:
            step = min(self._max_chunk, total - pos)
            self._sanitize_into(tail[pos : pos + step], self._clean[:step])
            self._run_ladder_warmup(self._clean[:step], gains)
            pos += step
        self._flush_denormal_zi()

    def set_state(self, new_state: MixBandState) -> None:
        """Update target Solo/Mute state; takes effect click-free with bounded 1x CPU."""
        if new_state == self._state:
            return
        self._state = new_state
        gains = new_state.band_gains()
        if new_state.is_neutral:
            if self._warmup_remaining > 0 and not self._wet.active and self._wet.value == 0.0:
                self._warmup_remaining = 0
                self._filter_active = False
                self._zero_filter_zi()
                return
            self._warmup_remaining = 0
            for sm in self._band_smoothers:
                sm.set_target(1.0)
            self._wet.set_target(0.0)
            return
        if not self._filter_active:
            self._zero_filter_zi()
            for i, sm in enumerate(self._band_smoothers):
                sm.snap(gains[i])
            self._wet.snap(0.0)
            self._warmup_remaining = self._live_warmup_samples
            self._filter_active = True
            if self._warmup_remaining == 0:
                self._wet.set_target(1.0)
        elif self._warmup_remaining > 0:
            for i, sm in enumerate(self._band_smoothers):
                sm.set_target(gains[i])
        else:
            for i, sm in enumerate(self._band_smoothers):
                sm.set_target(gains[i])
            self._wet.set_target(1.0)

    def _run_ladder_warmup(self, clean: np.ndarray, gains: tuple[float, ...]) -> None:
        np = self._np
        stages = self._stages
        sosfilt_ip = self._sosfilt
        n = clean.shape[0]
        sz = self.channels * n
        rest = self._rest_flat[:sz].reshape(self.channels, n)
        high = self._high_flat[:sz].reshape(self.channels, n)
        out_sum = self._sum_flat[:sz].reshape(self.channels, n)
        np.copyto(rest, clean.T)
        out_sum.fill(0.0)
        has_sum = False
        for idx in range(self._num_stages - 1, -1, -1):
            lp_sos, hp_sos, ap_sos = stages[idx]
            np.copyto(high, rest)
            sosfilt_ip(hp_sos, high, self._hp_zi[idx])
            sosfilt_ip(lp_sos, rest, self._lp_zi[idx])
            if has_sum:
                sosfilt_ip(ap_sos, out_sum, self._ap_zi[idx])
            g = gains[idx + 1]
            if g == 1.0:
                out_sum += high
            elif g != 0.0:
                high *= g
                out_sum += high
            has_sum = True

    def _flush_zi_group(
        self,
        zi_list: list[np.ndarray],
        abs_buf: np.ndarray,
        abs_0: np.ndarray,
        abs_1: np.ndarray,
        m_a: np.ndarray,
        m_b: np.ndarray,
        mask_3d: np.ndarray,
    ) -> None:
        np = self._np
        thr = _ZI_FLUSH_THRESHOLD
        for zi in zi_list:
            np.absolute(zi, out=abs_buf)
            np.less(abs_0, thr, out=m_a)
            np.less(abs_1, thr, out=m_b)
            np.logical_and(m_a, m_b, out=m_a)
            if m_a.any():
                np.copyto(zi, 0.0, where=mask_3d)

    def _flush_denormal_zi(self) -> None:
        self._flush_zi_group(
            self._lp_zi, self._zi_abs4, self._zi_abs4_0, self._zi_abs4_1, self._zi_m4a, self._zi_m4b, self._zi_m4_3d
        )
        self._flush_zi_group(
            self._hp_zi, self._zi_abs4, self._zi_abs4_0, self._zi_abs4_1, self._zi_m4a, self._zi_m4b, self._zi_m4_3d
        )
        self._flush_zi_group(
            self._ap_zi, self._zi_abs2, self._zi_abs2_0, self._zi_abs2_1, self._zi_m2a, self._zi_m2b, self._zi_m2_3d
        )

    def _process_filtered_chunk(self, buf: np.ndarray, *, dry_warmup: bool = False) -> None:
        np = self._np
        stages = self._stages
        sosfilt_ip = self._sosfilt
        n = buf.shape[0]
        clean = self._clean[:n]
        self._sanitize_into(buf, clean)
        sz = self.channels * n
        rest = self._rest_flat[:sz].reshape(self.channels, n)
        high = self._high_flat[:sz].reshape(self.channels, n)
        out_sum = self._sum_flat[:sz].reshape(self.channels, n)
        np.copyto(rest, clean.T)
        gvec = self._gain_vec[:n]

        if self._num_stages == 0:
            self._band_smoothers[0].fill(gvec, n)
            np.multiply(rest, gvec, out=out_sum)
        else:
            out_sum.fill(0.0)
            has_sum = False
            for idx in range(self._num_stages - 1, -1, -1):
                lp_sos, hp_sos, ap_sos = stages[idx]
                np.copyto(high, rest)
                sosfilt_ip(hp_sos, high, self._hp_zi[idx])
                sosfilt_ip(lp_sos, rest, self._lp_zi[idx])
                if has_sum:
                    sosfilt_ip(ap_sos, out_sum, self._ap_zi[idx])
                self._band_smoothers[idx + 1].fill(gvec, n)
                high *= gvec
                out_sum += high
                has_sum = True
            self._band_smoothers[0].fill(gvec, n)
            rest *= gvec
            out_sum += rest
            for idx in range(self._num_stages + 1, MIX_BAND_COUNT):
                self._band_smoothers[idx].fill(gvec, n)
            self._flush_denormal_zi()

        if dry_warmup:
            return
        if self._wet.active:
            wvec = self._wet_vec[:n]
            self._wet.fill(wvec, n)
            np.copyto(rest, clean.T)
            out_sum -= rest
            out_sum *= wvec
            out_sum += rest
            np.copyto(buf, out_sum.T)
        elif self._wet.target >= 1.0:
            np.copyto(buf, out_sum.T)

        if not self._wet.active and self._wet.target == 0.0:
            self._filter_active = False
            self._zero_filter_zi()

    def process_in_place(self, audio: np.ndarray) -> None:
        """Process 2-D ``(frames, channels)`` float64 *audio* in-place."""
        n_total = audio.shape[0]
        if n_total == 0 or not self._filter_active:
            return
        pos = 0
        while pos < n_total and self._filter_active:
            step = min(self._max_chunk, n_total - pos)
            if self._warmup_remaining > 0:
                step = min(step, self._warmup_remaining)
                self._process_filtered_chunk(audio[pos : pos + step], dry_warmup=True)
                self._warmup_remaining -= step
                if self._warmup_remaining == 0 and not self._state.is_neutral:
                    self._wet.set_target(1.0)
            else:
                if self._wet.active and self._wet.target == 0.0:
                    step = min(step, self._wet.remaining)
                self._process_filtered_chunk(audio[pos : pos + step], dry_warmup=False)
            pos += step

    def process(self, audio: np.ndarray) -> np.ndarray:
        """Return a processed float64 copy of 1-D or 2-D *audio*."""
        np = self._np
        arr = np.asarray(audio, dtype=np.float64)
        was_1d = arr.ndim == 1
        work = arr[:, np.newaxis].copy() if was_1d else arr.copy()
        self.process_in_place(work)
        return work[:, 0] if was_1d else work
