"""Pulse alignment and musical key from the same mono samples as TempoCNN."""
import numpy as np


def attacks(samples, sr):
    """High-resolution spectral flux. Keep the strongest edge per 45 ms."""
    hop, width = 32, 256
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(samples, width // 2), width)[::hop]
    window = np.hanning(width).astype(np.float32)
    flux = np.empty(len(frames))
    previous = np.zeros(width // 2 + 1)
    for start in range(0, len(frames), 4096):
        spec = np.abs(np.fft.rfft(frames[start:start + 4096] * window))
        # Low frequencies add weight to kick attacks compared with offbeat hats.
        rise = np.maximum(0, np.diff(spec, axis=0, prepend=previous[None, :]))
        flux[start:start + len(spec)] = rise.sum(axis=1) + 2 * rise[:, :5].sum(axis=1)
        previous = spec[-1]
    radius = round(0.0225 * sr / hop)
    local = np.lib.stride_tricks.sliding_window_view(np.pad(flux, radius), 2 * radius + 1)
    peaks = np.flatnonzero((flux == local.max(axis=1)) &
                           (flux > max(flux.max() * 0.035, np.median(flux) * 3)))
    # Rising edge peaks just before the centre of a Hann window.
    times = (peaks * hop + width / 8) / sr
    # The zero-padded left boundary displaces the first flux maximum.
    times[peaks == 0] = 0.0
    return times, flux[peaks]


def pulse_grid(samples, sr, bpm):
    """Fit an integer beat lattice to repeated attacks, preserving metric level.

    A phase is meaningful only if the same pulse is supported across the clip.
    Return the time of an actual supported beat, not a predicted bar number.
    """
    duration = len(samples) / sr
    if duration < 4 or bpm <= 0:
        return None
    times, weights = attacks(samples, sr)
    if len(times) < 6:
        return None
    period = 60 / bpm
    tolerance = min(0.035, period * 0.085)
    bins = round(period / 0.004)
    distance = np.minimum(np.arange(bins), bins - np.arange(bins)) * period / bins
    kernel = np.fft.rfft(np.exp(-0.5 * (distance / (tolerance / 2)) ** 2))

    def folded(t, w, interval):
        indices = np.rint(t / interval * bins).astype(int) % bins
        hist = np.bincount(indices, weights=w, minlength=bins)
        return np.fft.irfft(np.fft.rfft(hist) * kernel, n=bins)

    scores = folded(times, weights, period)
    peak = int(np.argmax(scores))
    # Equally strong subdivisions are ambiguous. Do not choose one arbitrarily.
    rivals = np.roll(distance, peak) > 2 * tolerance
    rival = np.max(scores[rivals])
    if scores[peak] < 1.06 * rival:
        return None
    phase = peak * period / bins
    for limit in (tolerance * 1.6, tolerance, tolerance * 0.75):
        beats = np.rint((times - phase) / period)
        match = np.abs(times - (phase + period * beats)) <= limit
        if match.sum() < 6:
            return None
        x, y, w = beats[match], times[match], weights[match]
        centre = np.average(x, weights=w)
        variance = np.sum(w * (x - centre) ** 2)
        if variance <= 0:
            return None
        period = np.sum(w * (x - centre) * y) / variance
        phase = np.average(y, weights=w) - period * centre
    if period <= 0 or abs(period * bpm / 60 - 1) > 0.006:
        return None
    if len(np.unique(x)) < max(6, duration / period * 0.28):
        return None
    # Dense hi-hats and syncopation dilute the on-beat share. Accept a weaker
    # global peak only when each third independently selects the same phase.
    strong = scores[peak] >= 1.12 * rival and w.sum() >= 0.24 * weights.sum()
    consistent = duration >= 24 and len(np.unique(x)) >= 0.5 * duration / period
    for third in range(3):
        part = (times >= duration * third / 3) & (times < duration * (third + 1) / 3)
        if not (part & match).any():
            return None
        share = weights[part & match].sum() / weights[part].sum()
        strong = strong and share >= 0.16
        if consistent:
            local = folded(times[part] - phase, weights[part], period)
            consistent = (share >= 0.09 and np.sum(part & match) >= 5
                          and distance[np.argmax(local)] <= min(0.012, tolerance / 2)
                          and local.max() >= local.mean() * 1.35)
    if not (strong or consistent):
        return None
    anchor = max(0.0, phase + x[0] * period)
    if anchor < 0.004:
        anchor = 0.0
    return float(60 / period), float(anchor)


# Pitch-class weights relative to the tonic. Prioritise the tonic triad and
# other diatonic degrees, allowing both natural and raised minor sevenths.
PROFILES = np.array([[6, 0, 2, 0, 4, 2.5, 0, 4.5, 0, 2, 0, 1.5],
                     [6, 0, 2, 4, 0, 2.5, 0, 4.5, 2, 0, 2, 0.7]])
PROFILES -= PROFILES.mean(axis=1, keepdims=True)
PROFILES /= np.linalg.norm(PROFILES, axis=1, keepdims=True)
NOTES = "C C# D D# E F F# G G# A A# B".split()
TEMPLATES = np.stack([np.roll(PROFILES, n, axis=1) for n in range(12)])


def _match(v):
    v = v - v.mean()
    return TEMPLATES @ v / max(np.linalg.norm(v), 1e-10)


def _peaks(spectrum, width, sr, low, relative, floor):
    peak = spectrum[:, 1:-1]
    row, col = np.nonzero((peak > spectrum[:, :-2]) & (peak >= spectrum[:, 2:]) &
                          (peak > spectrum.max(axis=1, keepdims=True) * relative) &
                          (peak > spectrum.max() * floor))
    col += 1
    keep = col >= round(low * width / sr)
    row, col = row[keep], col[keep]
    left, mid, right = np.log(
        np.maximum(1e-12, spectrum[row[:, None], col[:, None] + np.arange(-1, 2)].T))
    freq = (col + 0.5 * (left - right) / (left + right - 2 * mid)) * sr / width
    pitch = 69 + 12 * np.log2(freq / 440)
    power = spectrum[row, col]
    return row, pitch, power, freq


def _short_key(samples, sr):
    """Pool tuned spectral peaks into chroma, then compare 24 major/minor keys."""
    width = 4096
    if len(samples) < sr * 2:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(samples, width)[::width // 4]
    # Median over overlapping frames suppresses short drum transients. Sample
    # uniformly across long tracks and bound the temporary FFT buffers.
    starts = np.arange(0, len(frames) - 4, 3)
    if len(starts) > 1200:
        starts = starts[np.linspace(0, len(starts) - 1, 1200, dtype=int)]
    limit = int(1400 * width / sr)
    window = np.hanning(width)
    spectrum = np.empty((len(starts), limit))
    for start in range(0, len(starts), 64):
        idx = starts[start:start + 64, None] + np.arange(5)
        block, inverse = np.unique(idx.ravel(), return_inverse=True)
        magnitudes = np.abs(np.fft.rfft(frames[block] * window))[:, :limit]
        spectrum[start:start + len(idx)] = np.median(magnitudes[inverse.reshape(idx.shape)], axis=1)
    row, pitch, power, freq = _peaks(spectrum, width, sr, 48, 0.10, 0.015)
    if len(row) < 8:
        return None
    tuning = np.average(np.exp(2j * np.pi * pitch), weights=power)
    if abs(tuning) < 0.10:
        return None
    pitch -= np.angle(tuning) / (2 * np.pi)
    nearest = np.rint(pitch)
    # Reduce the influence of sub-bass and kick resonance on the tonic.
    strength = power * np.clip(freq / 110, 0.4, 1) * np.exp(-0.5 * ((pitch - nearest) / 0.25) ** 2)
    chroma = np.zeros((len(spectrum), 12))
    np.add.at(chroma, (row, nearest.astype(int) % 12), strength)
    # Compress per-frame energy so a few loud attacks cannot decide the key.
    chroma /= np.sqrt(np.maximum(chroma.sum(axis=1, keepdims=True), 1e-10))
    total = chroma.sum(axis=0)
    if np.count_nonzero(total > total.max() * 0.12) < 2:
        return None

    # Check whether the tonic and the mode survive splitting the track. A
    # stable fifth without a clear third is evidence for a root only.
    scores = _match(total)
    root, mode = np.unravel_index(scores.argmax(), scores.shape)
    best = scores[root, mode]
    other_root = np.max(np.delete(scores, root, axis=0))
    if best < 0.55 or best - other_root < 0.045:
        return None
    parts = []
    for chunk in np.array_split(chroma, 5):
        local = _match(chunk.sum(axis=0))
        if local.max() > 0.35:
            parts.append(local.argmax())
    if sum(i // 2 == root for i in parts) < 4:
        return None
    third = total[(root + (3 if mode else 4)) % 12]
    opposite = total[(root + (4 if mode else 3)) % 12]
    if (abs(tuning) < 0.20 or best - scores[root, 1 - mode] < 0.035
            or parts.count(root * 2 + mode) < 4
            or third < max(total.sum() * 0.035, opposite * 1.25)):
        return NOTES[root] + " unknown"
    return NOTES[root] + (" minor" if mode else " major")


def _sustained_chroma(samples, sr):
    """Score pitches that persist across three overlapping long windows."""
    width = 8192
    if len(samples) < 8 * sr:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(samples, width)[::width // 4]
    # Sample whole triples, never treat distant slices as neighbours.
    centres = np.arange(1, len(frames) - 1)
    if len(centres) > 1300:
        centres = centres[np.linspace(0, len(centres) - 1, 1300, dtype=int)]
    window = np.hanning(width)
    limit = int(2400 * width / sr)
    parts = []
    for start in range(0, len(centres), 96):
        indices = centres[start:start + 96, None] + np.arange(-1, 2)
        block, inv = np.unique(indices.ravel(), return_inverse=True)
        spectrum = np.abs(np.fft.rfft(frames[block] * window))[:, :limit]
        row, pitch, power, _ = _peaks(spectrum, width, sr, 34, 0.02, 0.002)
        # The fifth partial of a bass note sits 14 cents below its major
        # third. Only suppress a peak when its stronger fundamental is
        # present in the very same frame at the expected frequency ratio.
        ordered = row * 128 + pitch
        target = ordered - 12 * np.log2(5)
        right = np.searchsorted(ordered, target)
        for neighbour in (right - 1, right):
            close = np.abs(ordered[neighbour] - target) < 0.07
            power[close & (power[neighbour] > 2 * power)] = 0
        # Match within about ten cents, allowing slight pitch motion.
        bins = np.rint(pitch * 10).astype(int)
        strength = np.zeros((len(block), 1000), dtype=np.float32)
        np.maximum.at(strength, (row, bins), power)
        wide = np.maximum.reduce([strength[:, :-2], strength[:, 1:-1], strength[:, 2:]])
        prev, mid, following = inv.reshape(indices.shape).T
        lookup = np.full(len(block), -1, dtype=int)
        lookup[mid] = np.arange(len(mid))
        index = lookup[row]
        keep = index >= 0
        index, bins = index[keep], bins[keep]
        weight = np.minimum.reduce([power[keep], wide[prev[index], bins - 1],
                                    wide[following[index], bins - 1]])
        good = weight > 0
        parts.append((start + index[good], pitch[keep][good], weight[good]))
    row, pitch, power = (np.concatenate(v) for v in zip(*parts))
    if len(row) < 12 or len(np.unique(row)) < len(centres) * 0.2:
        return None
    tuning = np.average(np.exp(2j * np.pi * pitch), weights=power)
    if abs(tuning) < 0.12:
        return None
    offset = np.angle(tuning) / (2 * np.pi)
    nearest = np.rint(pitch - offset)
    error = np.abs(pitch - offset - nearest)
    # Account for local background between semitones. Separate registers keep
    # the bass from masking the notes distinguishing major from minor.
    salience = power ** 0.72 * (np.exp(-0.5 * (error / 0.16) ** 2)
                                - 0.55 * np.exp(-0.5 * ((0.5 - error) / 0.13) ** 2))
    band = np.searchsorted([47, 67], pitch)
    chroma = np.zeros((len(centres), 3, 12))
    np.add.at(chroma, (row, band, nearest.astype(int) % 12), salience)

    def combine(frames):
        positive = np.maximum(frames.sum(axis=0), 0)
        energy = positive.sum(axis=1, keepdims=True)
        # Limit the boost for near-silent bands.
        scaled = positive / np.maximum(energy, max(energy.max() * 0.1, 1e-10))
        return np.array([0.28, 0.38, 0.34]) @ scaled

    return combine(chroma), [combine(c) for c in np.array_split(chroma, 5)], tuning


def estimate_key(samples, sr):
    """Return key, tentative flag and estimated tuning relative to A440."""
    # Isolated clicks can excite several adjacent FFT peaks in each long
    # window. Reject these before interpreting spectral leakage as harmony.
    hop = max(1, sr // 50)
    count = len(samples) // hop
    if not count:
        return None, False, 0
    level = np.max(np.abs(samples[:count * hop].reshape(count, hop)), axis=1)
    if np.count_nonzero(level > level.max() * 0.02) < count * 0.20:
        return None, False, 0
    primary = _short_key(samples, sr)
    sustained = _sustained_chroma(samples, sr)
    if sustained is None:
        return primary, False, 0
    total, sections, tuning = sustained
    cents = round(100 * np.angle(tuning) / (2 * np.pi))
    if abs(cents) < 15 or abs(tuning) < 0.18:
        cents = 0

    if np.count_nonzero(total > total.max() * 0.10) < 2:
        return primary, False, cents if primary else 0
    scores = _match(total)
    root, mode = np.unravel_index(scores.argmax(), scores.shape)
    best = scores[root, mode]
    rival = np.delete(scores, root, axis=0).max()
    votes = [_match(section).argmax() for section in sections if section.sum() > 0]
    support = sum(i // 2 == root for i in votes)
    complete = primary and not primary.endswith(" unknown")
    if (support < 3 or best < 0.40 or best - rival < 0.07
            or (primary and primary.split()[0] != NOTES[root])):
        return primary, False, cents if primary else 0

    third = total[(root + (3 if mode else 4)) % 12]
    opposite = total[(root + (4 if mode else 3)) % 12]
    candidate = NOTES[root] + (" minor" if mode else " major")
    margin = best - scores[root, 1 - mode]
    if not primary and max(total[(root + 7) % 12], third) < 0.04 * total.sum():
        return None, False, 0
    if complete:
        if max(third, opposite) < total.sum() * 0.018 and support >= 4:
            return NOTES[root] + " unknown", False, cents
        if primary == candidate:
            return primary, False, cents
        if (votes.count(root * 2 + mode) >= 4 and third > 2 * opposite
                and third > total.sum() * 0.06 and margin > 0.05):
            return candidate, True, cents
        return primary, False, cents

    if (votes.count(root * 2 + mode) < 3 or margin < 0.025
            or third < max(total.sum() * 0.035, opposite * 1.15)):
        return NOTES[root] + " unknown", False, cents
    return candidate, True, cents


def musical_key(samples, sr):
    return estimate_key(samples, sr)[0]
