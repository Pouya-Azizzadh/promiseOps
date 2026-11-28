import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from dummy_bundle import write_dummy_bundle
from sklearn.dummy import DummyClassifier

from promiseops.api.bundle import load_bundle
from promiseops.bundle import file_sha256 as sha256_file


def _edit_release(release_dir: Path, **changes) -> None:
    path = release_dir / "release.json"
    data = json.loads(path.read_text())
    for key, value in changes.items():
        if value is _DELETE:
            data.pop(key, None)
        else:
            data[key] = value
    path.write_text(json.dumps(data))


_DELETE = object()


def test_valid_bundle_loads(tmp_path):
    release = write_dummy_bundle(tmp_path, prevalence=0.2)
    bundle = load_bundle(tmp_path)
    assert bundle is not None
    assert bundle.model_version == release["model_version"]
    assert bundle.feature_names == tuple(release["features"])
    assert bundle.model_sha256 == sha256_file(tmp_path / "model.joblib")


def test_predict_risk_reorders_and_ignores_extra_columns(tmp_path):
    write_dummy_bundle(tmp_path, prevalence=0.2)
    bundle = load_bundle(tmp_path)
    cols = list(reversed(bundle.feature_names)) + ["unrelated"]
    frame = pd.DataFrame([dict.fromkeys(cols, 0.0)])
    risk = bundle.predict_risk(frame)
    assert risk == pytest.approx(0.2)
    assert 0.0 <= risk <= 1.0


def test_predict_risk_missing_column_raises(tmp_path):
    write_dummy_bundle(tmp_path)
    bundle = load_bundle(tmp_path)
    frame = pd.DataFrame([dict.fromkeys(bundle.feature_names[1:], 0.0)])
    with pytest.raises(KeyError):
        bundle.predict_risk(frame)


def test_extra_release_keys_ignored(tmp_path):
    write_dummy_bundle(tmp_path)
    _edit_release(tmp_path, anything="goes")
    assert load_bundle(tmp_path) is not None


def test_missing_dir(tmp_path):
    assert load_bundle(tmp_path / "nope") is None


def test_missing_release_json(tmp_path):
    write_dummy_bundle(tmp_path)
    (tmp_path / "release.json").unlink()
    assert load_bundle(tmp_path) is None


def test_invalid_json(tmp_path):
    write_dummy_bundle(tmp_path)
    (tmp_path / "release.json").write_text("{not json")
    assert load_bundle(tmp_path) is None


def test_release_not_object(tmp_path):
    write_dummy_bundle(tmp_path)
    (tmp_path / "release.json").write_text("[1, 2]")
    assert load_bundle(tmp_path) is None


@pytest.mark.parametrize("version", [_DELETE, 3, None, ""])
def test_bad_model_version(tmp_path, version):
    write_dummy_bundle(tmp_path)
    _edit_release(tmp_path, model_version=version)
    assert load_bundle(tmp_path) is None


@pytest.mark.parametrize("sha", ["abc", "A" * 64, "g" * 64, 5, None, "a" * 65])
def test_bad_sha_format(tmp_path, sha):
    write_dummy_bundle(tmp_path)
    _edit_release(tmp_path, model_sha256=sha)
    assert load_bundle(tmp_path) is None


def test_sha_mismatch_release_edit_does_not_unpickle(tmp_path, monkeypatch):
    write_dummy_bundle(tmp_path)
    _edit_release(tmp_path, model_sha256="0" * 64)

    def boom(*args, **kwargs):
        raise AssertionError("joblib.load called on unverified bytes")

    monkeypatch.setattr(joblib, "load", boom)
    assert load_bundle(tmp_path) is None


def test_sha_mismatch_flipped_byte_does_not_unpickle(tmp_path, monkeypatch):
    write_dummy_bundle(tmp_path)
    model_path = tmp_path / "model.joblib"
    raw = bytearray(model_path.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    model_path.write_bytes(bytes(raw))

    def boom(*args, **kwargs):
        raise AssertionError("joblib.load called on unverified bytes")

    monkeypatch.setattr(joblib, "load", boom)
    assert load_bundle(tmp_path) is None


def test_missing_model_file(tmp_path):
    write_dummy_bundle(tmp_path)
    (tmp_path / "model.joblib").unlink()
    assert load_bundle(tmp_path) is None


@pytest.mark.parametrize("names", [["a", "b", "a"], [], _DELETE, "a", ["a", ""], ["a", 1]])
def test_bad_feature_names(tmp_path, names):
    write_dummy_bundle(tmp_path)
    _edit_release(tmp_path, features=names)
    assert load_bundle(tmp_path) is None


def test_model_without_positive_class(tmp_path):
    write_dummy_bundle(tmp_path)
    cols = ["a", "b"]
    model = DummyClassifier(strategy="prior").fit(pd.DataFrame(0.0, index=range(10), columns=cols), [0] * 10)
    joblib.dump(model, tmp_path / "model.joblib")
    _edit_release(tmp_path, model_sha256=sha256_file(tmp_path / "model.joblib"), features=cols)
    assert load_bundle(tmp_path) is None


def test_integrity_failure_logs_fixed_reason_without_details(tmp_path, caplog):
    write_dummy_bundle(tmp_path)
    _edit_release(tmp_path, model_sha256="0" * 64)
    with caplog.at_level("WARNING", logger="promiseops.api"):
        assert load_bundle(tmp_path) is None
    record = caplog.records[-1]
    assert record.event == "bundle_invalid"
    assert record.getMessage() == "bundle integrity check failed"
    assert "0" * 64 not in caplog.text


def test_feature_contract_mismatch(tmp_path):
    write_dummy_bundle(tmp_path)
    _edit_release(tmp_path, feature_contract_sha256="0" * 64)
    assert load_bundle(tmp_path) is None


def test_failure_logs_fixed_reason(tmp_path, caplog):
    with caplog.at_level("WARNING", logger="promiseops.api"):
        assert load_bundle(tmp_path) is None
    record = caplog.records[-1]
    assert record.event == "bundle_invalid"
    assert record.getMessage() == "bundle files missing"


def test_no_joblib_written_in_repo(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    before = {p for p in repo.rglob("*.joblib") if ".venv" not in p.parts}
    write_dummy_bundle(tmp_path)
    after = {p for p in repo.rglob("*.joblib") if ".venv" not in p.parts}
    assert after == before


def test_importing_the_api_does_not_import_mlflow():
    import subprocess
    import sys

    code = "import sys, promiseops.api, promiseops.api.bundle; sys.exit('mlflow' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
