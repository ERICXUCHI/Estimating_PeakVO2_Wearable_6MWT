"""Compute an optimized pulse template for a PPG segment.

"""

import numpy as np
from scipy.optimize import least_squares
from scipy import signal as scipy_signal
from tqdm.auto import tqdm

TEMPLATE_POINTS = 64
MIN_HEART_RATE_BPM = 30.0
MAX_HEART_RATE_BPM = 220.0
MIN_TIME_SCALE = 0.75
MAX_TIME_SCALE = 1.30
MIN_SCALED_TEMPLATE_SECONDS = 0.375
MAX_SCALED_TEMPLATE_SECONDS = 1.0
CONSTRAINT_EPSILON_SECONDS = 1e-6
PERIOD_CHANGE_REFERENCE_RATIO = 0.10
PERIOD_CHANGE_PENALTY_WEIGHT = 2.5
BOUNDARY_PERIOD_PRIOR_WEIGHT = 0.8
BOUNDARY_CHANGE_PENALTY_WEIGHT = 3.0
BOUNDARY_PEAK_REWARD_WEIGHT = 0.25


def hampel_filter(data, window_size=5, n_sigmas=3):
    """Replace local spikes with the Hampel-window median."""
    values = np.asarray(data, dtype=float)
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


def process_ppg_naive(raw_ppg, fs=83.0):
    """Run the canonical PPG preprocessing pipeline.

    The stages are raw, Hampel-filtered, high-pass filtered at 1.5 Hz,
    low-pass filtered at 10 Hz, and percentile-scaled. The final stage maps
    the signal's 1st and 99th percentiles to -1 and +1.
    """
    raw_ppg = np.asarray(raw_ppg, dtype=float)
    if fs <= 20.0:
        raise ValueError(
            "fs must be greater than 20 Hz for the 10 Hz low-pass filter."
        )
    if len(raw_ppg) < 16:
        raise ValueError("PPG signal is too short to filter.")

    hampel_ppg = hampel_filter(
        raw_ppg, window_size=5, n_sigmas=3
    )
    nyquist = fs / 2.0
    highpass_cutoff = 1.5 / nyquist
    lowpass_cutoff = 10.0 / nyquist

    highpass_b, highpass_a = scipy_signal.butter(
        3, highpass_cutoff, btype="high"
    )
    highpass_ppg = scipy_signal.filtfilt(
        highpass_b, highpass_a, hampel_ppg
    )
    lowpass_b, lowpass_a = scipy_signal.butter(
        3, lowpass_cutoff, btype="low"
    )
    lowpass_ppg = scipy_signal.filtfilt(
        lowpass_b, lowpass_a, highpass_ppg
    )

    percentile_1 = np.percentile(lowpass_ppg, 1)
    percentile_99 = np.percentile(lowpass_ppg, 99)
    percentile_range = percentile_99 - percentile_1
    if percentile_range > 0:
        scaled_ppg = (
            2.0 * (lowpass_ppg - percentile_1) / percentile_range - 1.0
        )
    else:
        scaled_ppg = np.zeros_like(lowpass_ppg)

    return (
        raw_ppg,
        hampel_ppg,
        highpass_ppg,
        lowpass_ppg,
        scaled_ppg,
    )


def detect_pulse_peaks(segment, fs):
    """Detect the more prominent of positive or negative PPG pulse peaks."""
    segment = np.asarray(segment, dtype=float)
    signal_range = np.percentile(segment, 95) - np.percentile(segment, 5)
    prominence = max(0.12 * signal_range, np.finfo(float).eps)
    distance = max(1, round(0.3 * fs))

    positive_peaks, positive_properties = scipy_signal.find_peaks(
        segment, distance=distance, prominence=prominence
    )
    negative_peaks, negative_properties = scipy_signal.find_peaks(
        -segment, distance=distance, prominence=prominence
    )
    positive_strength = np.sum(
        positive_properties.get("prominences", [])
    )
    negative_strength = np.sum(
        negative_properties.get("prominences", [])
    )
    if positive_strength >= negative_strength:
        return positive_peaks
    return negative_peaks


def periodic_interpolation_weights(phase, n_points):
    """Return a linear interpolation matrix for a periodic template."""
    phase = np.mod(np.asarray(phase, dtype=float), 1.0)
    position = phase * n_points
    left = np.floor(position).astype(int) % n_points
    fraction = position - np.floor(position)
    right = (left + 1) % n_points

    weights = np.zeros((len(phase), n_points), dtype=float)
    rows = np.arange(len(phase))
    weights[rows, left] = 1.0 - fraction
    weights[rows, right] += fraction
    return weights


def warped_phase(normalized_time, time_scale, phase_shift):
    """Map pulse-local time to template phase."""
    return np.mod(
        (normalized_time - 0.5) / time_scale + 0.5 + phase_shift,
        1.0,
    )


def second_difference_matrix(n_points):
    """Periodic second-difference operator used to smooth the template."""
    matrix = np.zeros((n_points, n_points), dtype=float)
    rows = np.arange(n_points)
    matrix[rows, rows] = -2.0
    matrix[rows, (rows - 1) % n_points] = 1.0
    matrix[rows, (rows + 1) % n_points] = 1.0
    return matrix


def select_smooth_peak_sequence(
        segment, fs, target_start_local, target_end_local):
    """Select pulse boundaries while penalizing adjacent period changes."""
    segment = np.asarray(segment, dtype=float)
    reference_peaks = detect_pulse_peaks(segment, fs)
    if len(reference_peaks) < 3:
        return reference_peaks

    reference_intervals = np.diff(reference_peaks) / fs
    plausible_reference = reference_intervals[
        (reference_intervals > MIN_SCALED_TEMPLATE_SECONDS)
        & (reference_intervals < MAX_SCALED_TEMPLATE_SECONDS)
    ]
    if len(plausible_reference):
        expected_period = float(np.median(plausible_reference))
    else:
        expected_period = 0.6

    signal_median = float(np.median(segment))
    reference_level = float(np.median(segment[reference_peaks]))
    orientation = 1.0 if reference_level >= signal_median else -1.0
    oriented_signal = orientation * segment
    signal_range = np.percentile(segment, 95) - np.percentile(segment, 5)
    candidate_prominence = max(
        0.03 * signal_range, np.finfo(float).eps
    )
    candidates, properties = scipy_signal.find_peaks(
        oriented_signal,
        distance=max(1, round(0.18 * fs)),
        prominence=candidate_prominence,
    )
    if len(candidates) < 4:
        return reference_peaks

    prominences = properties["prominences"]
    prominence_scale = max(float(np.median(prominences)), 1e-8)
    normalized_prominence = np.clip(
        prominences / prominence_scale, 0.0, 5.0
    )
    minimum_period = MIN_SCALED_TEMPLATE_SECONDS
    maximum_period = MAX_SCALED_TEMPLATE_SECONDS

    start_candidates = np.flatnonzero(
        (candidates <= target_start_local)
        & (candidates >= target_start_local - round(maximum_period * fs))
    )
    if len(start_candidates) == 0:
        return reference_peaks

    states = {}
    backpointers = {}
    for first in start_candidates:
        for second in range(first + 1, len(candidates)):
            period = (candidates[second] - candidates[first]) / fs
            if period >= maximum_period:
                break
            if period <= minimum_period:
                continue
            period_cost = (
                BOUNDARY_PERIOD_PRIOR_WEIGHT
                * (np.log(period / expected_period) / np.log(1.25)) ** 2
            )
            state = (first, second)
            states[state] = (
                period_cost
                - BOUNDARY_PEAK_REWARD_WEIGHT
                * normalized_prominence[second]
            )
            backpointers[state] = None

    for middle in range(len(candidates)):
        incoming = [
            (state, cost)
            for state, cost in states.items()
            if state[1] == middle
        ]
        if not incoming:
            continue
        for last in range(middle + 1, len(candidates)):
            period = (candidates[last] - candidates[middle]) / fs
            if period >= maximum_period:
                break
            if period <= minimum_period:
                continue

            period_cost = (
                BOUNDARY_PERIOD_PRIOR_WEIGHT
                * (np.log(period / expected_period) / np.log(1.25)) ** 2
            )
            best_cost = np.inf
            best_previous = None
            for previous_state, previous_cost in incoming:
                previous_period = (
                    candidates[middle]
                    - candidates[previous_state[0]]
                ) / fs
                change_cost = (
                    BOUNDARY_CHANGE_PENALTY_WEIGHT
                    * (
                        np.log(period / previous_period)
                        / np.log1p(PERIOD_CHANGE_REFERENCE_RATIO)
                    ) ** 2
                )
                cost = (
                    previous_cost
                    + period_cost
                    + change_cost
                    - BOUNDARY_PEAK_REWARD_WEIGHT
                    * normalized_prominence[last]
                )
                if cost < best_cost:
                    best_cost = cost
                    best_previous = previous_state

            state = (middle, last)
            if best_previous is not None and (
                state not in states or best_cost < states[state]
            ):
                states[state] = best_cost
                backpointers[state] = best_previous

    terminal_states = [
        (state, cost)
        for state, cost in states.items()
        if candidates[state[1]] >= target_end_local
    ]
    if not terminal_states:
        return reference_peaks

    state, _ = min(terminal_states, key=lambda item: item[1])
    selected_indices = [state[1]]
    while state is not None:
        selected_indices.append(state[0])
        state = backpointers[state]
    selected_indices = np.unique(selected_indices)
    return candidates[selected_indices]


def collect_pulses(signal, fs, target_start, target_end):
    """Detect complete peak-to-peak pulses covering the target segment."""
    margin = int(round(3.0 * fs))
    search_start = max(0, target_start - margin)
    search_end = min(len(signal), target_end + margin)
    local_peaks = select_smooth_peak_sequence(
        signal[search_start:search_end],
        fs,
        target_start - search_start,
        target_end - search_start,
    )
    peaks = local_peaks + search_start

    min_samples = int(np.floor(60.0 * fs / MAX_HEART_RATE_BPM))
    max_samples = int(np.ceil(60.0 * fs / MIN_HEART_RATE_BPM))
    pulses = []
    for start, end in zip(peaks[:-1], peaks[1:]):
        duration = end - start
        if duration < min_samples or duration > max_samples:
            continue
        duration_seconds = duration / fs
        minimum_possible_length = duration_seconds * MIN_TIME_SCALE
        maximum_possible_length = duration_seconds * MAX_TIME_SCALE
        if (
            maximum_possible_length
            <= MIN_SCALED_TEMPLATE_SECONDS
            + CONSTRAINT_EPSILON_SECONDS
            or minimum_possible_length
            >= MAX_SCALED_TEMPLATE_SECONDS
            - CONSTRAINT_EPSILON_SECONDS
        ):
            continue
        if end <= target_start or start >= target_end:
            continue

        values = np.asarray(signal[start:end], dtype=float)
        normalized_time = np.arange(len(values), dtype=float) / len(values)
        pulses.append({
            "start": int(start),
            "end": int(end),
            "duration_seconds": duration_seconds,
            "values": values,
            "time": normalized_time,
        })

    return pulses


def initialize_template(pulses, center, scale, n_points):
    """Initialize the template with the median of normalized pulse shapes."""
    phase = np.arange(n_points, dtype=float) / n_points
    normalized_pulses = []
    for pulse in pulses:
        values = (pulse["values"] - center) / scale
        resampled = np.interp(phase, pulse["time"], values)
        resampled -= np.mean(resampled)
        pulse_std = np.std(resampled)
        if pulse_std > 1e-8:
            resampled /= pulse_std
        normalized_pulses.append(resampled)

    template = np.median(np.asarray(normalized_pulses), axis=0)
    template -= np.mean(template)
    template_std = np.std(template)
    if template_std < 1e-8:
        raise ValueError("Pulse amplitude variation is too small to initialize the template.")
    return template / template_std


def pulse_time_scale_bounds(pulse):
    """Return feasible time-scale bounds for one pulse."""
    duration_seconds = pulse["duration_seconds"]
    minimum_time_scale = max(
        MIN_TIME_SCALE,
        (
            MIN_SCALED_TEMPLATE_SECONDS
            + CONSTRAINT_EPSILON_SECONDS
        ) / duration_seconds,
    )
    maximum_time_scale = min(
        MAX_TIME_SCALE,
        (
            MAX_SCALED_TEMPLATE_SECONDS
            - CONSTRAINT_EPSILON_SECONDS
        ) / duration_seconds,
    )
    if minimum_time_scale >= maximum_time_scale:
        raise ValueError(
            "No time scale satisfies the 0.375-1.0 second template duration constraint."
        )
    return minimum_time_scale, maximum_time_scale


def fit_pulse_parameters(pulses, template, center, scale, initial):
    """Jointly fit all pulses with an adjacent-period change penalty."""
    initial = np.asarray(initial, dtype=float).copy()
    lower_bounds = []
    upper_bounds = []
    for index, pulse in enumerate(pulses):
        minimum_time_scale, maximum_time_scale = (
            pulse_time_scale_bounds(pulse)
        )
        initial[index, 2] = np.clip(
            initial[index, 2],
            np.log(minimum_time_scale),
            np.log(maximum_time_scale),
        )
        lower_bounds.extend([
            0.02, -5.0, np.log(minimum_time_scale), -0.15
        ])
        upper_bounds.extend([
            8.0, 5.0, np.log(maximum_time_scale), 0.15
        ])

    def residual(flat_parameters):
        parameters = flat_parameters.reshape(len(pulses), 4)
        residual_blocks = []
        scaled_lengths = []
        for pulse, pulse_parameters in zip(pulses, parameters):
            gain, offset, log_time_scale, phase_shift = pulse_parameters
            time_scale = np.exp(log_time_scale)
            phase = warped_phase(
                pulse["time"], time_scale, phase_shift
            )
            design = periodic_interpolation_weights(
                phase, len(template)
            )
            observed = (pulse["values"] - center) / scale
            prediction = offset + gain * (design @ template)
            residual_blocks.append(prediction - observed)
            residual_blocks.append(np.array([
                0.35 * log_time_scale,
                0.35 * phase_shift / 0.08,
            ]))
            scaled_lengths.append(
                pulse["duration_seconds"] * time_scale
            )

        # Penalize relative changes in adjacent optimized pulse lengths. A
        # 10% change corresponds to one reference unit in this residual.
        log_length_changes = np.diff(np.log(scaled_lengths))
        change_penalty = (
            PERIOD_CHANGE_PENALTY_WEIGHT
            * log_length_changes
            / np.log1p(PERIOD_CHANGE_REFERENCE_RATIO)
        )
        residual_blocks.append(change_penalty)
        return np.concatenate(residual_blocks)

    lower_bounds = np.asarray(lower_bounds, dtype=float)
    upper_bounds = np.asarray(upper_bounds, dtype=float)
    initial_flat = initial.ravel()
    interior_margin = 1e-9 * (
        1.0 + np.maximum(np.abs(lower_bounds), np.abs(upper_bounds))
    )
    initial_flat = np.clip(
        initial_flat,
        lower_bounds + interior_margin,
        upper_bounds - interior_margin,
    )

    result = least_squares(
        residual,
        initial_flat,
        bounds=(lower_bounds, upper_bounds),
        loss="linear",
        max_nfev=250,
    )
    return result.x.reshape(len(pulses), 4)


def update_template(pulses, parameters, center, scale, n_points):
    """Solve the shared-template least-squares problem for fixed pulse scales."""
    design_blocks = []
    target_blocks = []
    for pulse, pulse_parameters in zip(pulses, parameters):
        gain, offset, log_time_scale, phase_shift = pulse_parameters
        phase = warped_phase(
            pulse["time"], np.exp(log_time_scale), phase_shift
        )
        weights = periodic_interpolation_weights(phase, n_points)
        observed = (pulse["values"] - center) / scale
        design_blocks.append(gain * weights)
        target_blocks.append(observed - offset)

    design = np.vstack(design_blocks)
    target = np.concatenate(target_blocks)
    smoothness = second_difference_matrix(n_points)
    smoothness_weight = 0.35 * np.sqrt(len(target) / n_points)

    augmented_design = np.vstack([design, smoothness_weight * smoothness])
    augmented_target = np.concatenate([target, np.zeros(n_points)])
    template, *_ = np.linalg.lstsq(
        augmented_design, augmented_target, rcond=None
    )

    # Remove the template's amplitude ambiguity while preserving predictions.
    template_mean = np.mean(template)
    template_std = np.std(template)
    if template_std < 1e-8:
        raise ValueError("The optimized template amplitude is too small.")
    template = (template - template_mean) / template_std

    adjusted = parameters.copy()
    old_gains = adjusted[:, 0].copy()
    adjusted[:, 0] = old_gains * template_std
    adjusted[:, 1] += old_gains * template_mean
    return template, adjusted


def _optimize_template(signal, fs, target_start, target_end, iterations=8):
    """Jointly optimize a template and per-pulse amplitude/time scales."""
    pulses = collect_pulses(signal, fs, target_start, target_end)
    target = np.asarray(signal[target_start:target_end], dtype=float)
    center = float(np.median(target))
    scale = float(np.std(target))

    template = initialize_template(
        pulses, center, scale, TEMPLATE_POINTS
    )
    parameters = np.tile(
        np.array([1.0, 0.0, 0.0, 0.0]), (len(pulses), 1)
    )

    for _ in range(iterations):
        parameters = fit_pulse_parameters(
            pulses, template, center, scale, parameters
        )
        template, parameters = update_template(
            pulses, parameters, center, scale, TEMPLATE_POINTS
        )

    reconstruction = np.full(target_end - target_start, np.nan)
    pulse_details = []
    for pulse, pulse_parameters in zip(pulses, parameters):
        gain, offset, log_time_scale, phase_shift = pulse_parameters
        time_scale = np.exp(log_time_scale)
        phase = warped_phase(pulse["time"], time_scale, phase_shift)
        normalized_prediction = (
            offset
            + gain
            * (periodic_interpolation_weights(
                phase, len(template)
            ) @ template)
        )
        prediction = center + scale * normalized_prediction

        overlap_start = max(pulse["start"], target_start)
        overlap_end = min(pulse["end"], target_end)
        if overlap_end > overlap_start:
            source_start = overlap_start - pulse["start"]
            source_end = overlap_end - pulse["start"]
            destination_start = overlap_start - target_start
            destination_end = overlap_end - target_start
            reconstruction[destination_start:destination_end] = (
                prediction[source_start:source_end]
            )

        pulse_details.append({
            "start": pulse["start"] / fs,
            "end": pulse["end"] / fs,
            "amplitude_scale": gain * scale,
            "amplitude_offset": center + offset * scale,
            "time_scale": time_scale,
            "scaled_template_length": (
                pulse["duration_seconds"] * time_scale
            ),
            "phase_shift": phase_shift,
        })

    valid = np.isfinite(reconstruction)
    if not np.all(valid):
        sample_indices = np.arange(len(reconstruction))
        reconstruction[~valid] = np.interp(
            sample_indices[~valid],
            sample_indices[valid],
            reconstruction[valid],
        )

    residual = target - reconstruction
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    nrmse = rmse / max(float(np.std(target)), 1e-8)
    fit_score = float(np.clip(1.0 - nrmse, 0.0, 1.0))
    ss_total = float(np.sum((target - np.mean(target)) ** 2))
    r_squared = 1.0 - float(np.sum(residual ** 2)) / max(ss_total, 1e-12)

    return {
        "template": template,
        "pulses": pulse_details,
        "reconstruction": reconstruction,
        "rmse": rmse,
        "nrmse": nrmse,
        "fit_score": fit_score,
        "r_squared": r_squared,
    }


def compute_ppg_template(
        signal, fs, center_time, window_seconds=5.0, iterations=8):
    """Compute a shared pulse template around ``center_time``.

    Parameters
    ----------
    signal : array-like
        Preprocessed PPG signal.
    fs : float
        Sampling frequency in Hz.
    center_time : float
        Center of the requested window in seconds.
    window_seconds : float, optional
        Window duration in seconds. Defaults to 5 seconds.
    iterations : int, optional
        Number of block-coordinate optimization iterations.

    Returns
    -------
    dict
        Optimized template, reconstruction, pulse parameters, fit metrics,
        and the selected signal/time window.
    """
    signal = np.asarray(signal, dtype=float)
    if fs <= 0:
        raise ValueError("fs must be positive.")
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive.")

    segment_samples = int(round(window_seconds * fs))
    if segment_samples < 3:
        raise ValueError("The requested window contains too few samples.")
    if len(signal) < segment_samples:
        raise ValueError(
            f"PPG recording is shorter than {window_seconds:g} seconds."
        )

    target_start = int(np.clip(
        round(center_time * fs) - segment_samples // 2,
        0,
        len(signal) - segment_samples,
    ))
    target_end = target_start + segment_samples
    result = _optimize_template(
        signal,
        fs,
        target_start,
        target_end,
        iterations=iterations,
    )
    result.update({
        "target_start": target_start,
        "target_end": target_end,
        "start_time": target_start / fs,
        "end_time": target_end / fs,
        "time": np.arange(target_start, target_end) / fs,
        "segment": signal[target_start:target_end],
        "fs": fs,
        "window_seconds": window_seconds,
    })
    return result


def process_ppg_template_matching(
        raw_ppg,
        fs,
        win=5.0,
        step=1.0,
        iterations=8,
        return_details=False,
        verbose=False):
    """Denoise PPG by averaging overlapping template reconstructions.

    The raw signal first passes through :func:`process_ppg_naive`. The low-pass
    output is then reconstructed in ``win``-second windows spaced ``step``
    seconds apart. Overlapping reconstructions contribute with equal weight,
    so with the default 5-second window and 1-second step, interior samples
    are averaged from approximately five independently fitted windows.

    Reflection padding extends the window grid beyond both recording edges,
    allowing edge samples to receive the same overlap treatment. If template
    optimization fails for an individual window, that window contributes its
    filtered input rather than leaving a gap. Finally, a third-order 10 Hz
    zero-phase low-pass filter suppresses residual window-transition changes.

    Parameters
    ----------
    raw_ppg : array-like
        Raw PPG samples.
    fs : float
        Sampling frequency in Hz.
    win : float, optional
        Window duration in seconds. Defaults to 5 seconds.
    step : float, optional
        Window step in seconds. Defaults to 1 second.
    iterations : int, optional
        Template-optimization iterations per window.
    return_details : bool, optional
        If true, return all preprocessing stages and diagnostics in a dict.
    verbose : bool, optional
        If true, periodically print window-processing progress.

    Returns
    -------
    numpy.ndarray or dict
        The template-matched PPG signal, or a diagnostics dictionary when
        ``return_details`` is true.
    """
    if fs <= 0:
        raise ValueError("fs must be positive.")
    if win <= 0 or step <= 0:
        raise ValueError("win and step must be positive.")
    if step > win:
        raise ValueError("step must not exceed win.")

    stages = process_ppg_naive(raw_ppg, fs)
    lowpass_ppg = np.asarray(stages[3], dtype=float)
    step_samples = int(round(step * fs))
    window_step_ratio = win / step
    rounded_overlap_count = int(round(window_step_ratio))
    has_integer_overlap = np.isclose(
        window_step_ratio, rounded_overlap_count, rtol=0.0, atol=1e-9
    )
    if has_integer_overlap:
        overlap_count = rounded_overlap_count
        # Tie the discrete window exactly to the step grid. This guarantees
        # five contributions per sample for the default win=5, step=1 even
        # when fs is non-integer.
        window_samples = overlap_count * step_samples
    else:
        overlap_count = int(np.ceil(window_step_ratio))
        window_samples = int(round(win * fs))
    effective_window_seconds = window_samples / fs

    if window_samples < 3 or step_samples < 1:
        raise ValueError("win or step is too short for the sampling rate.")
    if len(lowpass_ppg) < window_samples:
        raise ValueError(
            f"PPG recording is shorter than the {win:g}-second window."
        )

    leading_window_count = max(0, overlap_count - 1)
    context_samples = int(round(3.0 * fs))
    left_extension = leading_window_count * step_samples
    left_padding = left_extension + context_samples
    right_padding = window_samples + context_samples
    padded_ppg = np.pad(
        lowpass_ppg,
        (left_padding, right_padding),
        mode="reflect",
    )

    final_grid_start = (
        (len(lowpass_ppg) - 1) // step_samples
    ) * step_samples
    original_window_starts = np.arange(
        -left_extension,
        final_grid_start + 1,
        step_samples,
        dtype=int,
    )

    reconstruction_sum = np.zeros_like(lowpass_ppg, dtype=float)
    contribution_count = np.zeros(len(lowpass_ppg), dtype=np.int32)
    successful_windows = 0
    failed_windows = 0
    failure_messages = []

    window_iterator = original_window_starts
    if verbose:
        window_iterator = tqdm(
            original_window_starts,
            total=len(original_window_starts),
            desc="Template matching",
            unit="window",
            dynamic_ncols=True,
        )
    for original_start in window_iterator:
        padded_start = original_start + left_padding
        center_sample = padded_start + window_samples // 2
        center_time = center_sample / fs

        try:
            result = compute_ppg_template(
                padded_ppg,
                fs,
                center_time=center_time,
                window_seconds=effective_window_seconds,
                iterations=iterations,
            )
            reconstructed_window = result["reconstruction"]
            result_start = result["target_start"] - left_padding
            successful_windows += 1
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            reconstructed_window = padded_ppg[
                padded_start:padded_start + window_samples
            ]
            result_start = original_start
            failed_windows += 1
            failure_messages.append(
                f"window starting at {original_start / fs:.3f}s: {error}"
            )

        result_end = result_start + len(reconstructed_window)
        overlap_start = max(0, result_start)
        overlap_end = min(len(lowpass_ppg), result_end)
        if overlap_end <= overlap_start:
            continue

        source_start = overlap_start - result_start
        source_end = source_start + (overlap_end - overlap_start)
        reconstruction_sum[overlap_start:overlap_end] += (
            reconstructed_window[source_start:source_end]
        )
        contribution_count[overlap_start:overlap_end] += 1

    template_matched_unfiltered_ppg = lowpass_ppg.copy()
    covered = contribution_count > 0
    template_matched_unfiltered_ppg[covered] = (
        reconstruction_sum[covered] / contribution_count[covered]
    )

    # Suppress residual discontinuities between independently reconstructed
    # overlapping windows using the same low-pass stage as
    # process_ppg_naive().
    nyquist = fs / 2.0
    lowpass_cutoff = 10.0 / nyquist
    lowpass_b, lowpass_a = scipy_signal.butter(
        3, lowpass_cutoff, btype="low"
    )
    template_matched_ppg = scipy_signal.filtfilt(
        lowpass_b,
        lowpass_a,
        template_matched_unfiltered_ppg,
    )

    if return_details:
        return {
            "raw_ppg": stages[0],
            "hampel_ppg": stages[1],
            "highpass_ppg": stages[2],
            "lowpass_ppg": stages[3],
            "scaled_ppg": stages[4],
            "template_matched_unfiltered_ppg": (
                template_matched_unfiltered_ppg
            ),
            "template_matched_ppg": template_matched_ppg,
            "contribution_count": contribution_count,
            "successful_windows": successful_windows,
            "failed_windows": failed_windows,
            "failure_messages": failure_messages,
            "win": win,
            "effective_win": effective_window_seconds,
            "step": step,
            "fs": fs,
        }
    return template_matched_ppg

    
