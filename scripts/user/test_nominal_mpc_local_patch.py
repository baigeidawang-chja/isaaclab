"""Pure offline regression tests for event timing and segmented persistence."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from analyze_nominal_mpc_local_patch import episodes, patch_events


class EventTests(unittest.TestCase):
    def test_dwell_and_confirmation(self):
        events = episodes([False, True, True, True, False, True], np.arange(1, 7) * 0.05, 3)
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0]["onset_s"], 0.1)
        self.assertAlmostEqual(events[0]["confirmation_s"], 0.2)

    def test_single_excursion_not_anomaly(self):
        self.assertEqual(episodes([False, True, False], [0.05, 0.1, 0.15], 2), [])

    def test_trailing_event_is_kept(self):
        self.assertEqual(episodes([True, True], [0.05, 0.1], 2)[0]["samples"], 2)

    def test_geometry_estimate(self):
        f = pd.DataFrame({"sample_time_s": [0.05, 0.1, 0.15, 0.2]})
        for w in ("front_left", "front_right", "rear_left", "rear_right"):
            f[f"wheel_center_{w}_x_m"] = [2.9, 3.0, 5.0, 5.1]
            f[f"wheel_center_{w}_y_m"] = 0.0
        result = patch_events(f, {"tiles": [{"name": "patch", "bounds_xy_m": [3, 5, -2, 2]}]})
        self.assertEqual(result["first_entry_s"], 0.1)
        self.assertEqual(result["all_exited_s"], 0.2)
        self.assertTrue(result["downstream_pass"])
        f["wheel_center_front_left_y_m"] = [0, 0, 2.1, 2.1]
        self.assertFalse(patch_events(f, {"tiles": [{"name": "patch", "bounds_xy_m": [3, 5, -2, 2]}]})["downstream_pass"])

    def test_journal_complete_and_partial_chunks(self):
        source = Path(__file__).resolve().parents[2] / "source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/evaluation/run_journal.py"
        spec = importlib.util.spec_from_file_location("run_journal", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            journal = module.RunJournal(root, chunk_steps=2)
            for i in range(3):
                journal.append({"step": i}, {"step": i})
            self.assertEqual(json.loads((root / "progress.json").read_text())["persisted_steps"], 2)
            journal.flush()
            self.assertEqual(json.loads((root / "progress.json").read_text())["persisted_steps"], 3)
            chunks = sorted((root / "chunks").glob("*.csv"))
            self.assertEqual(pd.concat([pd.read_csv(p) for p in chunks]).step.tolist(), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
