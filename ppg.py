"""Read the recordings, clean the PPG signal, find the heart beats and describe the rhythm."""
import numpy as np
from scipy import signal
from scipy.io import loadmat
from scipy.ndimage import percentile_filter

FS = 125  # samples per second


class Recording:
    """20 minutes of finger PPG and ECG from one person."""

    def __init__(self, number, name, af, ppg, ecg):
        self.number = number
        self.name = name
        self.af = af  # 1 = atrial fibrillation, 0 = normal rhythm
        self.raw = fill_gaps(ppg)
        self.ecg = fill_gaps(ecg)
        self.ppg = bandpass(self.raw, 0.5, 8)
        self.beats = find_ppg_beats(self.ppg)

    def windows(self, seconds=30):
        length = seconds * FS
        result = []
        for start in range(0, len(self.ppg) - length + 1, length):
            inside = (self.beats >= start) & (self.beats < start + length)
            result.append(Window(self, self.ppg[start:start + length], self.beats[inside] - start))
        return result

    def f1_score(self):
        """The pulse reaches the finger later than the ECG, so I use the delay that fits best."""
        reference = find_ecg_beats(self.ecg)
        delays = np.arange(-0.6, 1.2, 0.02)
        matches = max(count_matches(reference + delay * FS, self.beats) for delay in delays)
        return 2 * matches / (len(reference) + len(self.beats))


class Window:
    """30 s of filtered PPG with its beats."""

    def __init__(self, recording, ppg, beats):
        self.person = recording.number
        self.af = recording.af
        self.ppg = ppg
        self.beats = beats
        self.good = self.similarity() >= 0.85

    def pulses(self):
        before, after = int(0.15 * FS), int(0.3 * FS)
        return np.array([self.ppg[b - before:b + after] for b in self.beats
                         if b >= before and b + after <= len(self.ppg)])

    def similarity(self):
        """How much the pulses look alike. Irregular gaps do not matter, or AF would count as bad signal."""
        pulses = self.pulses()
        if len(pulses) < 10:  # less than 20 beats per minute
            return 0
        average = np.mean([(p - p.mean()) / p.std() for p in pulses], axis=0)
        return np.mean([np.corrcoef(p, average)[0, 1] for p in pulses])

    def features(self):
        """Dividing by the average gap removes the effect of the heart rate."""
        gaps = np.diff(self.beats) / FS
        changes = np.abs(np.diff(gaps)) / gaps.mean()
        heights = np.ptp(self.pulses(), axis=1)
        return {
            "heart rate (bpm)": 60 / np.median(gaps),
            "variation of the gaps": gaps.std() / gaps.mean(),
            "RMSSD": np.sqrt(np.mean(changes ** 2)),
            "typical change": np.median(changes),
            "share of big changes": np.mean(changes > 0.1),
            "variation of the pulse height": heights.std() / heights.mean(),
        }

    def gap_changes(self, length=100):
        """The network needs a fixed length, so the rest is 0."""
        gaps = np.diff(self.beats) / FS
        changes = np.diff(gaps) / gaps.mean()
        row = np.zeros(length)
        row[:len(changes)] = changes[:length]
        return row


def load_recordings():
    recordings = []
    for file in ["non_af", "af"]:
        data = loadmat(f"data/mimic_perform_{file}_data.mat", squeeze_me=True, struct_as_record=False)["data"]
        for person in data:
            recordings.append(Recording(len(recordings), person.fix.subj_id, int(person.fix.af_status),
                                        person.ppg.v, person.ekg.v))
    return recordings


def fill_gaps(x):
    x = np.array(x, dtype=float)
    missing = np.isnan(x)
    x[missing] = np.interp(np.flatnonzero(missing), np.flatnonzero(~missing), x[~missing])
    return x


def bandpass(x, low, high):
    sos = signal.butter(2, [low, high], "bandpass", fs=FS, output="sos")
    return signal.sosfiltfilt(sos, x)


def find_ppg_beats(ppg):
    """Position of the steepest rise of every pulse."""
    slope = np.gradient(ppg)
    strong = percentile_filter(slope, 98, size=6 * FS)
    return signal.find_peaks(slope, height=0.3 * strong, distance=int(0.3 * FS))[0]


def find_ecg_beats(ecg):
    """Position of the R peaks, the reference for the PPG beats."""
    sharp = bandpass(ecg, 8, 25) ** 2
    energy = np.convolve(sharp, np.ones(12) / 12, mode="same")  # 0.1 s
    strong = percentile_filter(energy, 98, size=6 * FS)
    return signal.find_peaks(energy, height=0.25 * strong, distance=int(0.25 * FS))[0]


def count_matches(expected, found, tolerance=0.15):
    """Every found beat counts only once."""
    right = np.clip(np.searchsorted(found, expected), 1, len(found) - 1)
    left = right - 1
    nearest = np.where(expected - found[left] < found[right] - expected, left, right)
    close = np.abs(found[nearest] - expected) <= tolerance * FS
    return len(np.unique(nearest[close]))
