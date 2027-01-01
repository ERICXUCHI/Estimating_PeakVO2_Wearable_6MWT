"""
Function process_ecg_naive is a simple ECG preprocessing pipeline used in paper.
"""

from fractions import Fraction

import numpy as np
from scipy import signal as scipy_signal
from tqdm.auto import tqdm

try:
    from .process_ppg import compute_ppg_template as _compute_template
except ImportError:
    from process_ppg import compute_ppg_template as _compute_template


TARGET_ECG_FS = 200.0
HAMPEL_WINDOW_SIZE = 5
HAMPEL_N_SIGMAS = 6.0
FINAL_LOWPASS_HZ = 50.0
NAIVE_HIGHPASS_HZ = 3.5
TEMPLATE_HIGHPASS_HZ = 1.5


def resample_ecg(raw_ecg, fs, target_fs=TARGET_ECG_FS):
    """Resample ECG to ``target_fs`` using polyphase anti-alias filtering."""
    values = np.asarray(raw_ecg, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError("raw_ecg must be one-dimensional.")
    if fs <= 0 or target_fs <= 0:
        raise ValueError("fs and target_fs must be positive.")
    if len(values) < 2:
        raise ValueError("ECG signal is too short to resample.")
    if not np.all(np.isfinite(values)):
        raise ValueError("raw_ecg contains NaN or infinite values.")

    if np.isclose(fs, target_fs, rtol=0.0, atol=1e-9):
        return values.copy()

    ratio = Fraction(float(target_fs) / float(fs)).limit_denominator(10000)
    resampled = scipy_signal.resample_poly(
        values,
        up=ratio.numerator,
        down=ratio.denominator,
    )

    # Keep the duration and output sampling grid deterministic even when the
    # rational approximation differs slightly from target_fs / fs.
    expected_length = max(2, int(round(len(values) * target_fs / fs)))
    if len(resampled) > expected_length:
        resampled = resampled[:expected_length]
    elif len(resampled) < expected_length:
        old_time = np.arange(len(resampled), dtype=np.float32) / target_fs
        new_time = np.arange(expected_length, dtype=np.float32) / target_fs
        resampled = np.interp(new_time, old_time, resampled)
    return np.asarray(resampled, dtype=np.float32)


def highpass_ecg(
        data,
        fs,
        cutoff_hz=TEMPLATE_HIGHPASS_HZ):
    """Apply a third-order zero-phase high-pass filter."""
    values = np.asarray(data, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError("data must be one-dimensional.")
    if not 0.0 < cutoff_hz < fs / 2.0:
        raise ValueError(
            f"cutoff_hz must be between 0 and Nyquist ({fs / 2:g} Hz)."
        )
    if len(values) < 16:
        return values.copy()
    sos = scipy_signal.butter(
        3,
        cutoff_hz,
        btype="high",
        fs=fs,
        output="sos",
    )
    return scipy_signal.sosfiltfilt(sos, values)


def percentile_scale_ecg(data):
    """Map the 1st and 99th percentiles to -1 and 1."""
    values = np.asarray(data, dtype=np.float32)
    percentile_1 = float(np.percentile(values, 1))
    percentile_99 = float(np.percentile(values, 99))
    percentile_range = percentile_99 - percentile_1
    if percentile_range <= 0.0:
        return np.zeros_like(values)
    return 2.0 * (values - percentile_1) / percentile_range - 1.0


def hampel_filter(
        data,
        window_size=HAMPEL_WINDOW_SIZE,
        n_sigmas=HAMPEL_N_SIGMAS):
    """Replace local ECG outliers with the sliding-window median."""
    values = np.asarray(data, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError("data must be one-dimensional.")
    if window_size < 1:
        raise ValueError("window_size must be positive.")
    if n_sigmas <= 0:
        raise ValueError("n_sigmas must be positive.")

    filtered = values.copy()
    half_window = window_size // 2
    for index in range(len(values)):
        start = max(0, index - half_window)
        end = min(len(values), index + half_window + 1)
        window = values[start:end]
        median = np.median(window)
        mad = np.median(np.abs(window - median))
        threshold = n_sigmas * 1.4826 * mad
        is_spike = (
            threshold > 0
            and abs(values[index] - median) > threshold
        )
        if mad == 0 and values[index] != median:
            is_spike = True
        if is_spike:
            filtered[index] = median
    return filtered


def process_ecg_naive(raw_ecg, fs, return_details=False):
    """Process ECG using Hampel, high-pass, and percentile scaling.

    This is the filtering-only pipeline previously implemented directly in
    ``readECG.py``. Unlike template matching, it preserves the original
    sampling rate.
    """
    values = np.asarray(raw_ecg, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError("raw_ecg must be one-dimensional.")
    if fs <= 2.0 * NAIVE_HIGHPASS_HZ:
        raise ValueError(
            f"fs must be greater than {2.0 * NAIVE_HIGHPASS_HZ:g} Hz."
        )
    if len(values) < 2:
        raise ValueError("ECG signal is too short to process.")
    if not np.all(np.isfinite(values)):
        raise ValueError("raw_ecg contains NaN or infinite values.")

    hampel_ecg = hampel_filter(
        values,
        window_size=HAMPEL_WINDOW_SIZE,
        n_sigmas=HAMPEL_N_SIGMAS,
    )
    if len(values) < 16:
        highpass_ecg = hampel_ecg.copy()
    else:
        sos = scipy_signal.butter(
            3,
            NAIVE_HIGHPASS_HZ,
            btype="high",
            fs=fs,
            output="sos",
        )
        highpass_ecg = scipy_signal.sosfiltfilt(sos, hampel_ecg)

    scaled_ecg = percentile_scale_ecg(highpass_ecg)

    if return_details:
        return {
            "raw_ecg": values,
            "hampel_ecg": hampel_ecg,
            "hampel_window_size": HAMPEL_WINDOW_SIZE,
            "hampel_n_sigmas": HAMPEL_N_SIGMAS,
            "highpass_ecg": highpass_ecg,
            "scaled_ecg": scaled_ecg,
            "processed_ecg": scaled_ecg,
            "highpass_hz": NAIVE_HIGHPASS_HZ,
            "fs": float(fs),
        }
    return scaled_ecg


def compute_ecg_template(
        signal,
        fs,
        center_time,
        window_seconds=5.0,
        iterations=8):
    """Fit the optimized periodic template to one ECG window."""
    result = _compute_template(
        signal,
        fs,
        center_time=center_time,
        window_seconds=window_seconds,
        iterations=iterations,
    )
    # Return a copy so ECG-specific metadata does not mutate a result owned by
    # the shared optimizer.
    result = dict(result)
    result["signal_type"] = "ECG"
    return result


def _template_match_windows(
        resampled_ecg,
        fs,
        win,
        step,
        iterations,
        verbose):
    """Reconstruct and average all overlapping ECG windows."""
    step_samples = int(round(step * fs))
    window_step_ratio = win / step
    rounded_overlap_count = int(round(window_step_ratio))
    has_integer_overlap = np.isclose(
        window_step_ratio,
        rounded_overlap_count,
        rtol=0.0,
        atol=1e-9,
    )
    if has_integer_overlap:
        overlap_count = rounded_overlap_count
        window_samples = overlap_count * step_samples
    else:
        overlap_count = int(np.ceil(window_step_ratio))
        window_samples = int(round(win * fs))
    effective_window_seconds = window_samples / fs

    if window_samples < 3 or step_samples < 1:
        raise ValueError("win or step is too short for the sampling rate.")
    if len(resampled_ecg) < window_samples:
        raise ValueError(
            f"ECG recording is shorter than the {win:g}-second window."
        )

    leading_window_count = max(0, overlap_count - 1)
    context_samples = int(round(3.0 * fs))
    left_extension = leading_window_count * step_samples
    left_padding = left_extension + context_samples
    right_padding = window_samples + context_samples
    padded_ecg = np.pad(
        resampled_ecg,
        (left_padding, right_padding),
        mode="reflect",
    )

    final_grid_start = (
        (len(resampled_ecg) - 1) // step_samples
    ) * step_samples
    original_window_starts = np.arange(
        -left_extension,
        final_grid_start + 1,
        step_samples,
        dtype=int,
    )

    reconstruction_sum = np.zeros_like(resampled_ecg, dtype=np.float32)
    contribution_count = np.zeros(len(resampled_ecg), dtype=np.int32)
    successful_windows = 0
    failed_windows = 0
    failure_messages = []

    window_iterator = original_window_starts
    if verbose:
        window_iterator = tqdm(
            original_window_starts,
            total=len(original_window_starts),
            desc="ECG template matching",
            unit="window",
            dynamic_ncols=True,
        )

    for original_start in window_iterator:
        padded_start = original_start + left_padding
        center_sample = padded_start + window_samples // 2
        center_time = center_sample / fs

        try:
            result = compute_ecg_template(
                padded_ecg,
                fs,
                center_time=center_time,
                window_seconds=effective_window_seconds,
                iterations=iterations,
            )
            reconstructed_window = result["reconstruction"]
            result_start = result["target_start"] - left_padding
            successful_windows += 1
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            reconstructed_window = padded_ecg[
                padded_start:padded_start + window_samples
            ]
            result_start = original_start
            failed_windows += 1
            failure_messages.append(
                f"window starting at {original_start / fs:.3f}s: {error}"
            )

        result_end = result_start + len(reconstructed_window)
        overlap_start = max(0, result_start)
        overlap_end = min(len(resampled_ecg), result_end)
        if overlap_end <= overlap_start:
            continue

        source_start = overlap_start - result_start
        source_end = source_start + overlap_end - overlap_start
        reconstruction_sum[overlap_start:overlap_end] += (
            reconstructed_window[source_start:source_end]
        )
        contribution_count[overlap_start:overlap_end] += 1

    reconstructed_ecg = resampled_ecg.copy()
    covered = contribution_count > 0
    reconstructed_ecg[covered] = (
        reconstruction_sum[covered] / contribution_count[covered]
    )
    return {
        "template_matched_unfiltered_ecg": reconstructed_ecg,
        "contribution_count": contribution_count,
        "successful_windows": successful_windows,
        "failed_windows": failed_windows,
        "failure_messages": failure_messages,
        "effective_win": effective_window_seconds,
    }


def _zero_phase_lowpass(data, fs, cutoff_hz):
    """Apply a third-order zero-phase Butterworth low-pass filter."""
    if cutoff_hz <= 0 or cutoff_hz >= fs / 2.0:
        raise ValueError(
            f"lowpass_hz must be between 0 and Nyquist ({fs / 2:g} Hz)."
        )
    sos = scipy_signal.butter(
        3,
        cutoff_hz,
        btype="low",
        fs=fs,
        output="sos",
    )
    return scipy_signal.sosfiltfilt(sos, np.asarray(data, dtype=np.float32))


def process_ecg_template_matching(
        raw_ecg,
        fs,
        win=5.0,
        step=1.0,
        iterations=8,
        lowpass_hz=FINAL_LOWPASS_HZ,
        return_details=False,
        verbose=False):
    """Process ECG using overlapping optimized-template reconstruction.

    Parameters
    ----------
    raw_ecg : array-like
        Raw ECG samples.
    fs : float
        Original ECG sampling frequency in Hz.
    win : float, optional
        Template-fitting window duration in seconds. Defaults to 5 seconds.
    step : float, optional
        Distance between adjacent windows in seconds. Defaults to 1 second.
    iterations : int, optional
        Block-coordinate template optimization iterations per window.
    lowpass_hz : float, optional
        Final low-pass cutoff. Defaults to 50 Hz.
    return_details : bool, optional
        Return all intermediate stages and diagnostics when true.
    verbose : bool, optional
        Display a tqdm progress bar when true.

    Returns
    -------
    numpy.ndarray or dict
        The percentile-scaled ECG at 200 Hz, or a dictionary containing all
        stages.
        When only the array is returned, its sampling rate is always
        :data:`TARGET_ECG_FS`.
    """
    if fs <= 0:
        raise ValueError("fs must be positive.")
    if win <= 0 or step <= 0:
        raise ValueError("win and step must be positive.")
    if step > win:
        raise ValueError("step must not exceed win.")
    if iterations < 1:
        raise ValueError("iterations must be at least 1.")

    resampled_ecg = resample_ecg(
        raw_ecg,
        fs,
        target_fs=TARGET_ECG_FS,
    )
    hampel_ecg = hampel_filter(
        resampled_ecg,
        window_size=HAMPEL_WINDOW_SIZE,
        n_sigmas=HAMPEL_N_SIGMAS,
    )
    highpass_template_ecg = highpass_ecg(
        hampel_ecg,
        TARGET_ECG_FS,
        cutoff_hz=TEMPLATE_HIGHPASS_HZ,
    )
    matching = _template_match_windows(
        highpass_template_ecg,
        TARGET_ECG_FS,
        win=win,
        step=step,
        iterations=iterations,
        verbose=verbose,
    )
    template_matched_ecg = _zero_phase_lowpass(
        matching["template_matched_unfiltered_ecg"],
        TARGET_ECG_FS,
        lowpass_hz,
    )
    scaled_ecg = percentile_scale_ecg(template_matched_ecg)

    if return_details:
        return {
            "raw_ecg": np.asarray(raw_ecg, dtype=np.float32),
            "original_fs": float(fs),
            "resampled_ecg": resampled_ecg,
            "hampel_ecg": hampel_ecg,
            "hampel_window_size": HAMPEL_WINDOW_SIZE,
            "hampel_n_sigmas": HAMPEL_N_SIGMAS,
            "highpass_ecg": highpass_template_ecg,
            "template_highpass_hz": TEMPLATE_HIGHPASS_HZ,
            "template_matched_unfiltered_ecg": (
                matching["template_matched_unfiltered_ecg"]
            ),
            "template_matched_ecg": template_matched_ecg,
            "scaled_ecg": scaled_ecg,
            "processed_ecg": scaled_ecg,
            "contribution_count": matching["contribution_count"],
            "successful_windows": matching["successful_windows"],
            "failed_windows": matching["failed_windows"],
            "failure_messages": matching["failure_messages"],
            "win": float(win),
            "effective_win": matching["effective_win"],
            "step": float(step),
            "iterations": int(iterations),
            "lowpass_hz": float(lowpass_hz),
            "fs": TARGET_ECG_FS,
        }
    return scaled_ecg


__all__ = [
    "FINAL_LOWPASS_HZ",
    "TARGET_ECG_FS",
    "TEMPLATE_HIGHPASS_HZ",
    "compute_ecg_template",
    "hampel_filter",
    "highpass_ecg",
    "percentile_scale_ecg",
    "process_ecg_naive",
    "process_ecg_template_matching",
    "resample_ecg",
]