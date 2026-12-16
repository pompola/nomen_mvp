import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pytest
from nomenmatch.dataio import load_config, split_train_test
from nomenmatch.pipeline import load_pairs


@pytest.fixture(scope="session")
def cfg():
    return load_config(str(ROOT / "config.yaml"))


@pytest.fixture(scope="session")
def data(cfg):
    pairs, q = load_pairs(cfg)
    train, test, seen = split_train_test(pairs, cfg)
    return pairs, train, test, seen, q
