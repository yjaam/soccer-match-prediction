import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import b3_LSTM_unimodal as joint


class UnimodalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.metadata = {name: {"key_col": "game_id", "feature_cols": ["feature"]}
                         for name in ("lineup", "player_stats")}

    def tearDown(self):
        self.tmp.cleanup()

    def write_inputs(self, split, ids, offset=0):
        for name, shift in (("lineup", 0), ("player_stats", 10)):
            frame = pd.DataFrame({"game_id": ids, "HG": [1 + i % 2 for i in range(len(ids))],
                                  "AG": [i % 2 for i in range(len(ids))],
                                  "feature": np.arange(len(ids)) + offset + shift})
            if name == "player_stats":
                frame = frame.iloc[::-1]
            frame.to_csv(self.path / f"nn_input_{name}_{split}.csv", index=False)

    def goals(self, split):
        return pd.read_csv(self.path / f"nn_input_lineup_{split}.csv")[["game_id", "HG", "AG"]]

    def test_merge_and_lazy_histories_match_preparation(self):
        ids = ["20200101_A_B", "20200102_A_C", "20200102_B_C",
               "20200103_B_A", "20210101_A_B"]
        self.write_inputs("TRAIN", ids)
        frame, cols = joint.load_merged_split("TRAIN", ("lineup", "player_stats"),
                                               self.metadata, self.path, self.goals("TRAIN"))
        self.assertEqual(cols, ["lineup__feature", "player_stats__feature"])
        np.testing.assert_array_equal(frame["player_stats__feature"], np.arange(5) + 10)
        dataset = joint.JointSequenceDataset(frame, cols, 3)
        expected = joint.preparation.build_sequences(frame, cols, 3)
        for i in range(len(frame)):
            sample = dataset[i]
            np.testing.assert_allclose(sample["x"].numpy()[:2], frame.loc[i, cols].to_numpy(dtype=float))
            np.testing.assert_allclose(sample["x"].numpy()[2:].reshape(expected[i].shape), expected[i])
        # A match on the same day cannot appear in another match's history.
        self.assertNotIn(1, dataset.history[2].ravel())

    def test_join_uses_canonical_labels_and_rejects_duplicates(self):
        self.write_inputs("TRAIN", ["20200101_A_B", "20200102_B_A"])
        path = self.path / "nn_input_player_stats_TRAIN.csv"
        frame = pd.read_csv(path)
        frame.loc[0, "HG"] = 99
        frame.to_csv(path, index=False)
        merged, _ = joint.load_merged_split("TRAIN", tuple(self.metadata), self.metadata,
                                             self.path, self.goals("TRAIN"))
        self.assertEqual(merged["HG"].tolist(), [1, 2])
        frame = pd.concat([frame, frame.iloc[:1]])
        frame.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            joint.load_merged_split("TRAIN", tuple(self.metadata), self.metadata,
                                    self.path, self.goals("TRAIN"))

    def test_end_to_end_training_and_artifacts(self):
        train_ids = [f"202001{day:02d}_A_B" for day in range(1, 13)]
        test_ids = [f"202002{day:02d}_A_B" for day in range(1, 4)]
        self.write_inputs("TRAIN", train_ids)
        self.write_inputs("TEST", test_ids, offset=20)
        (self.path / "nn_module_metadata.json").write_text(json.dumps({"modules": self.metadata}))
        argv = ["b3_LSTM_unimodal.py", "--modules", "lineup", "player_stats",
                "--epochs", "1", "--seq-len", "2", "--batch-size", "4"]
        with patch.object(joint, "FINAL_DATA_DIR", self.path), \
             patch.object(joint, "MISC_DIR", self.path), \
             patch.object(joint, "RESULT_DATA_DIR", self.path), \
             patch.object(joint, "MODEL_PATH", self.path / "model.pt"), \
             patch.object(joint, "PRED_PATH", self.path / "test.csv"), \
             patch.object(joint, "TRAIN_PRED_PATH", self.path / "train.csv"), \
             patch.object(joint, "SUMMARY_PATH", self.path / "summary.json"), \
             patch.object(sys, "argv", argv):
            # The default argument of load_merged_split is bound at definition time.
            original = joint.load_merged_split
            with patch.object(joint, "load_merged_split",
                              side_effect=lambda split, modules, meta: original(split, modules, meta, self.path, self.goals(split))):
                joint.main()
        preds = pd.read_csv(self.path / "test.csv")
        self.assertEqual(preds["game_id"].tolist(), test_ids)
        self.assertTrue((preds[["lambda_home", "lambda_away"]] > 0).all().all())
        self.assertEqual(len(pd.read_csv(self.path / "train.csv")), len(train_ids))
        summary = json.loads((self.path / "summary.json").read_text())
        self.assertEqual(summary["best_epoch"], 1)
        checkpoint = torch.load(self.path / "model.pt", map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["feature_cols"], ["lineup__feature", "player_stats__feature"])
        self.assertEqual(checkpoint["config"]["seq_len"], 2)


if __name__ == "__main__":
    unittest.main()