import json

import numpy as np
import pandas as pd

from src.evaluation.io import save_csv, save_json


class TestSaveJson:
    def test_round_trips_plain_dict(self, tmp_path):
        path = save_json({"a": 1, "b": [1, 2, 3]}, tmp_path / "sub" / "result.json")
        assert path.exists()
        assert json.loads(path.read_text()) == {"a": 1, "b": [1, 2, 3]}

    def test_coerces_numpy_scalars_and_arrays(self, tmp_path):
        obj = {
            "int": np.int64(5),
            "float": np.float32(1.5),
            "arr": np.array([1, 2, 3]),
            "flag": np.bool_(True),
        }
        path = save_json(obj, tmp_path / "result.json")
        loaded = json.loads(path.read_text())
        assert loaded == {"int": 5, "float": 1.5, "arr": [1, 2, 3], "flag": True}

    def test_creates_parent_directories(self, tmp_path):
        path = save_json({}, tmp_path / "a" / "b" / "c.json")
        assert path.parent.exists()


class TestSaveCsv:
    def test_writes_readable_csv(self, tmp_path):
        df = pd.DataFrame({"x": [1, 2], "y": ["a", "b"]})
        path = save_csv(df, tmp_path / "table.csv")
        loaded = pd.read_csv(path)
        pd.testing.assert_frame_equal(loaded, df)
