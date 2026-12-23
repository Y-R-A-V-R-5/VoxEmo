import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import load_config  # noqa: E402
from tests.synthetic_data import make_synthetic_raw  # noqa: E402


@pytest.fixture(scope="session")
def raw_root(tmp_path_factory):
    return make_synthetic_raw(tmp_path_factory.mktemp("raw"))


@pytest.fixture()
def cfg(raw_root, tmp_path):
    c = load_config()
    c["data"]["raw_root"] = str(raw_root)
    c["data"]["metadata_dir"] = str(tmp_path / "meta")
    c["data"]["validation"]["n_jobs"] = 1
    c["datasets"] = ["RAVDESS", "SAVEE", "TESS", "CREMA-D"]
    c["preprocessing"]["duration"]["target_sec"] = 1.0
    c["features"]["params"]["n_mfcc"] = 13
    c["features"]["cache_dir"] = str(tmp_path / "features")
    c["features"]["n_jobs"] = 1
    c["training"]["epochs"] = 3
    c["training"]["early_stopping"]["patience"] = 3
    return copy.deepcopy(c)
