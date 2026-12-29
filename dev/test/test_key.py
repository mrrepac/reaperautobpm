"""Known tonal test signals, including strong bass partials and detuning."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine" / "src"))
from musical_analysis import estimate_key, NOTES
from tempocnn_engine import SR, load_audio


def signal(root, intervals, cents=0, partials=1, bass=0):
    t = np.arange(9 * SR) / SR

    def tone(midi):
        phase = 2 * np.pi * 440 * 2 ** ((midi - 69 + cents / 100) / 12) * t
        return sum(np.sin(phase * k) / k for k in range(1, partials + 1))

    audio = sum(tone(root + offset) for offset in intervals)
    if bass:
        audio += bass * tone(root - 24)
    return (audio / np.max(abs(audio))).astype(np.float32)


def progression(root, chords, tail=2):
    """Three-second triads followed by an optional quiet tail."""
    tones = {chord: signal(root + chord[0], [0, chord[1], 7])[:3 * SR]
             for chord in set(chords)}
    return np.concatenate([*(tones[c] for c in chords), np.zeros(tail * SR, np.float32)])


class KeyTests(unittest.TestCase):
    def test_repeated_phrase_without_closing_chord(self):
        # Each chord lasts 1.5 s. The five voting sections straddle
        # chord changes, but the two six-second phrases match exactly.
        for mode, chords in [
            ('major', [(0, 4), (5, 4), (2, 3), (7, 4)]),
            ('minor', [(0, 3), (8, 4), (3, 4), (10, 4)]),
        ]:
            for root in (48, 49, 55, 57):
                with self.subTest(mode=mode, root=root):
                    tones = progression(root, chords, tail=0).reshape(4, -1)
                    phrase = tones[:, :round(1.5 * SR)].flatten()
                    audio = np.concatenate([phrase, 0.8 * phrase])
                    key, tentative, _ = estimate_key(audio, SR)
                    self.assertEqual(key, NOTES[root % 12] + ' ' + mode)
                    self.assertTrue(tentative)

    def test_closing_tonic_across_keys(self):
        # (semitones above tonic, interval to third)
        major, dominant, relative = (0, 4), (7, 4), (9, 3)
        minor, fifth_minor = (0, 3), (7, 3)
        cases = [
            ([major, dominant, (2, 3), dominant], 'major'),
            ([major, relative, (5, 4), relative], 'major'),
            # The last major chord resolves a minor progression.
            ([minor, fifth_minor, (3, 4), fifth_minor], 'minor'),
        ]
        for root in range(60, 72):
            for sequence, mode in cases:
                with self.subTest(root=root, sequence=sequence):
                    audio = progression(root, sequence * 2 + [major])
                    key, tentative, _ = estimate_key(audio, SR)
                    self.assertEqual(key, NOTES[root % 12] + ' ' + mode)
                    self.assertTrue(tentative)

    def test_cut_loop_and_unrelated_ending(self):
        chords = [(0, 4), (7, 4), (2, 3), (7, 4)] * 2
        cut = progression(60, chords + [(0, 4)], tail=0)
        unrelated = progression(60, chords + [(6, 4)])
        for audio in (cut, unrelated):
            self.assertIsNone(estimate_key(audio, SR)[0])

    def test_bass_partials_across_keys(self):
        t = np.arange(9 * SR) / SR
        for partials, bass in [(4, 3), (6, 7), (8, 1.5)]:
            for mode, notes in [('major', [0, 4, 7]), ('minor', [0, 3, 7]), ('unknown', [0, 7])]:
                for root in range(60, 72):
                    with self.subTest(root=root, mode=mode, partials=partials):
                        x = signal(root, notes, -19 if root % 2 else 23, partials, bass)
                        x = x * (0.75 + 0.24 * np.sin(2 * np.pi * 1.7 * t))
                        x += np.sin(2 * np.pi * 77 * t) * 0.4 * np.exp(-40 * (t % 0.53))
                        key, _, _ = estimate_key(x, SR)
                        self.assertEqual(key, NOTES[root % 12] + ' ' + mode)

    def test_tuning_and_transposition(self):
        for offset in (-40, -24, 0, 24, 45):
            key, tentative, cents = estimate_key(signal(60, [0, 3, 7], offset), SR)
            self.assertEqual(key, 'C minor')
            self.assertFalse(tentative)
            self.assertAlmostEqual(cents, offset, delta=1)

    def test_avoid_inventing_harmony(self):
        for path in (Path(__file__).resolve().parents[1] / 'test_audio').glob('click_*.wav'):
            self.assertIsNone(estimate_key(load_audio(str(path)), SR)[0], path.name)
        for x in [np.zeros(SR * 12), np.random.default_rng(421).normal(0, 0.1, SR * 12),
                  signal(60, [0]), np.concatenate([signal(60, [0, 3, 7]), signal(66, [0, 4, 7])])]:
            self.assertIsNone(estimate_key(x, SR)[0])


if __name__ == "__main__":
    unittest.main()
