"""Loader tests, using synthetic pickles in PPG-DaLiA's documented layout.

The real dataset is a 2.7 GB download, so these build files in the same
shape instead. They exist mainly so a malformed archive fails with a
message that says what is wrong, rather than a bare KeyError.
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ppg_hr.data as data


def write_subject(tmp_path: Path, d: dict, sid: str = "S99") -> Path:
    folder = tmp_path / sid
    folder.mkdir()
    with open(folder / f"{sid}.pkl", "wb") as f:
        pickle.dump(d, f, protocol=2)
    return tmp_path


def valid(seconds: int = 60) -> dict:
    """A well-formed subject, including the (n, 1) activity column."""
    return {
        "signal": {
            "wrist": {
                "BVP": np.random.randn(64 * seconds, 1).astype(np.float32),
                "ACC": np.random.randn(32 * seconds, 3).astype(np.float32),
            }
        },
        "label": np.full(27, 70.0),
        "activity": np.full(4 * seconds, 1.0).reshape(-1, 1),
    }


def test_loads_documented_layout(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "RAW", write_subject(tmp_path, valid()))
    s = data.load_subject("S99")
    assert s.ppg.ndim == 1 and len(s.ppg) == 64 * 60
    assert s.acc.shape == (32 * 60, 3)
    assert s.activity.ndim == 1  # the (n, 1) column is flattened
    assert s.duration_s == pytest.approx(60.0)


def test_missing_signal_names_what_was_found(tmp_path, monkeypatch):
    d = valid()
    del d["signal"]["wrist"]["BVP"]
    monkeypatch.setattr(data, "RAW", write_subject(tmp_path, d))
    with pytest.raises(KeyError, match="BVP"):
        data.load_subject("S99")


def test_wrong_acc_shape_is_rejected(tmp_path, monkeypatch):
    d = valid()
    d["signal"]["wrist"]["ACC"] = np.zeros((32 * 60, 2))
    monkeypatch.setattr(data, "RAW", write_subject(tmp_path, d))
    with pytest.raises(ValueError, match="3-axis"):
        data.load_subject("S99")


def test_empty_labels_are_rejected(tmp_path, monkeypatch):
    """An empty label array would otherwise yield a silent empty benchmark."""
    d = valid()
    d["label"] = np.array([])
    monkeypatch.setattr(data, "RAW", write_subject(tmp_path, d))
    with pytest.raises(ValueError, match="no heart-rate labels"):
        data.load_subject("S99")


def test_missing_subject_points_at_the_download(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "RAW", tmp_path)
    with pytest.raises(FileNotFoundError, match="download_dalia"):
        data.load_subject("S1")


def test_compact_archive_verifies_and_preserves_input_channels(tmp_path, monkeypatch):
    import hashlib
    import io
    import zipfile

    from scripts import download_dalia

    raw = valid()
    raw["signal"]["chest"] = {"ECG": np.zeros(42000)}
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as archive:
        for i in range(1, 16):
            archive.writestr(f"PPG_FieldStudy/S{i}/S{i}.pkl", pickle.dumps(raw))
    source = tmp_path / "uci.zip"
    with zipfile.ZipFile(source, "w") as outer:
        outer.writestr("data.zip", inner.getvalue())
    dest = tmp_path / "processed"
    with pytest.raises(SystemExit, match="checksum"):
        download_dalia.compact(source, dest)
    assert not dest.exists()

    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(download_dalia, "ARCHIVE_SHA256", digest)
    download_dalia.compact(source, dest)
    monkeypatch.setattr(data, "RAW", dest)
    assert data.available_subjects() == [f"S{i}" for i in range(1, 16)]
    subject = data.load_subject("S1")
    np.testing.assert_array_equal(subject.ppg, raw["signal"]["wrist"]["BVP"].ravel())
    np.testing.assert_array_equal(subject.acc, raw["signal"]["wrist"]["ACC"])
    np.testing.assert_array_equal(subject.hr, raw["label"])
    np.testing.assert_array_equal(subject.activity, raw["activity"].ravel())
    with (dest / "S1" / "S1.pkl").open("rb") as stream:
        assert set(pickle.load(stream)["signal"]) == {"wrist"}
