import tempfile
import unittest
from pathlib import Path

import numpy as np

from audio_lab import digest, read
from pace_trial import variants, export, sr
from worker import vox_options


class TrialTests(unittest.TestCase):
    def test_compact_is_optional(self):
        self.assertEqual(vox_options({}, "cpu"), {})
        self.assertEqual(vox_options({"compact_vox": True}, "cpu")["max_len"], 68)
        for value, device in [(True, "cuda"), ("false", "cpu")]:
            with self.assertRaises(ValueError):
                vox_options({"compact_vox": value}, device)

    def test_invalid_alignment(self):
        for centers in [[], [.001], [.4, .41], [.8], [1.]]:
            with self.assertRaises(ValueError):
                variants(np.ones(sr), centers, .7, .9, 2.)

    def test_blind_export(self):
        x = .1*np.sin(2*np.pi*200*np.arange(2*sr)/sr)
        clips = variants(x, [.25, .4], .7, .9, 2.)
        self.assertLess(len(clips["pace"]), len(x))
        self.assertEqual(len(clips["pace"]), len(clips["joint"]))
        np.testing.assert_array_equal(clips["stress"][:sr//2], x[:sr//2])
        self.assertGreater(abs(clips["stress"]).max(), abs(x).max())
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"trial"
            export(folder, clips)
            key = read(folder/"key.json")
            self.assertEqual({v["condition"] for v in key.values()}, set(clips))
            for token, row in key.items():
                self.assertEqual(digest(folder/"listen"/(token+".wav")), row["sha256"])
                self.assertLess(abs(row["LUFS"] + 22), .25)
