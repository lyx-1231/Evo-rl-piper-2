import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


SCRIPT_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "finalize_recovery_intervention_labels.py"
)
SPEC = importlib.util.spec_from_file_location("finalize_recovery_intervention_labels", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
labels = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = labels
SPEC.loader.exec_module(labels)


class FinalizeRecoveryInterventionLabelsTest(unittest.TestCase):
    def test_successful_recovery_is_added_to_intervention_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / "data" / "chunk-000"
            episode_dir = root / "meta" / "episodes" / "chunk-000"
            data_dir.mkdir(parents=True)
            episode_dir.mkdir(parents=True)

            data = pa.table(
                {
                    "index": pa.array([0, 1, 2, 3], type=pa.int64()),
                    "episode_index": pa.array([0, 0, 0, 0], type=pa.int64()),
                    labels.INTERVENTION_FIELD: pa.array([1, 0, 0, 0], type=pa.float32()),
                    labels.RECOVERY_FIELD: pa.array([0, 1, 1, 1], type=pa.float32()),
                    labels.RECOVERY_SUCCESS_FIELD: pa.array([-1, 1, 0, -1], type=pa.int64()),
                }
            )
            pq.write_table(data, data_dir / "file-000.parquet")

            episode_columns = {
                "episode_index": pa.array([0], type=pa.int64()),
            }
            for stat_name in labels.STAT_NAMES:
                column_name = f"stats/{labels.INTERVENTION_FIELD}/{stat_name}"
                element_type = pa.int64() if stat_name == "count" else pa.float64()
                episode_columns[column_name] = pa.array([[1.0]], type=pa.list_(element_type))
            pq.write_table(
                pa.table(episode_columns),
                episode_dir / "file-000.parquet",
            )
            (root / "meta" / "stats.json").write_text(
                json.dumps({labels.INTERVENTION_FIELD: {}}),
                encoding="utf-8",
            )

            result = labels.finalize_dataset(root)

            updated = pq.read_table(data_dir / "file-000.parquet")
            np.testing.assert_array_equal(
                updated[labels.INTERVENTION_FIELD].to_numpy(),
                np.array([1, 1, 0, 0], dtype=np.float32),
            )
            self.assertEqual(result["manual_frames"], 1)
            self.assertEqual(result["successful_recovery_frames"], 1)
            self.assertEqual(result["final_intervention_frames"], 2)


if __name__ == "__main__":
    unittest.main()
