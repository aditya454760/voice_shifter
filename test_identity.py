import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import identity
import lab
import worker
from audio_lab import digest, save


class PairedTests(unittest.TestCase):
    def test_holdout_scores(self):
        vectors = np.array([[1., 0.], [0., 1.], [.6, .8]])
        rows = list(identity.compare_holds(vectors.__getitem__, [0, 1], [("sample", 2)]))
        self.assertEqual(rows[0], ("held1", "held0", 0.))
        self.assertEqual(rows[-1], ("sample", "mean", .7))
        with self.assertRaises(ValueError):
            list(identity.compare_holds(vectors.__getitem__, [0], []))

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            asset = folder/"weights"
            asset.write_bytes(b"abc")
            save(folder/"manifest.json", {"siblings": [
                dict(rfilename="weights", size=3, lfs=dict(sha256=digest(asset)))]})
            identity.check_model(folder, ["weights"])
            asset.write_bytes(b"xyz")
            with self.assertRaises(ValueError):
                identity.check_model(folder, ["weights"])

    def test_paired_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            engine = dict(python="python", weights="model", device="cpu")
            save(base/"runtime.json", dict(chatter=engine, vox=engine))
            with patch.object(lab,"checked"), patch.object(lab.subprocess,"run") as run:
                lab.generate(base, base/"run45", reference_only=True)
                a, b = run.call_args_list
                self.assertEqual(a.args[0][-1], "cpu")
                self.assertEqual(b.args[0][-1], "reference")
                self.assertEqual(Path(b.args[0][2]).name, "offline_worker.py")

    def test_stale_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            out, ref, plan = [folder/name for name in ("sample.wav","reference.wav","plan.json")]
            for p in (out, ref, plan):
                p.write_bytes(b"test")
            save(out.with_suffix(".json"), dict(sha256=digest(out),
                 reference_sha256=digest(ref), plan_sha256=digest(plan)))
            self.assertTrue(worker.cached(out, folder))
            for p in (out, ref, plan):
                p.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    worker.cached(out, folder)
                p.write_bytes(b"test")
