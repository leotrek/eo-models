import hashlib
import json
from pathlib import Path

import h5py  # type: ignore[import-untyped]
import numpy as np
import pytest
from dataset import forest, goes, synthetic
from model import Config, detect
from predict import evaluate, export


def test_synthetic(tmp_path: Path) -> None:
    scene = synthetic()
    scores = detect(scene.bt, scene.valid)
    np.testing.assert_equal(scores, detect(scene.bt, scene.valid))
    assert np.isnan(scores[:4]).all()
    assert scene.reference is not None
    assert evaluate(scores, scene.reference)["f1"] == 1
    export(scene, scores, Config(), tmp_path)
    points = json.loads((tmp_path / "hotspots.geojson").read_text())["features"]
    assert len(points) == 2
    for point in points:
        props = point["properties"]
        assert 0.5 <= props["confidence"] <= 1 and props["time"] == scene.time
        idx = (props["row"], props["column"])
        assert point["geometry"]["coordinates"] == [scene.lon[idx], scene.lat[idx]]
    with np.load(tmp_path / "scores.npz") as data:
        np.testing.assert_equal(scores, data["scores"])


def test_unknown_and_quiet() -> None:
    s = synthetic()
    s.bt[1] = s.bt[0] + 2
    assert np.nanmax(detect(s.bt, s.valid)) == 0
    s.valid[:] = False
    assert np.isnan(detect(s.bt, s.valid)).all()
    s.valid[25, 25] = True
    assert np.isnan(detect(s.bt, s.valid)).all()


def test_metrics() -> None:
    a = np.array([0.8, 0.9, 0, 0, np.nan, 0.9], dtype="f4")
    b = np.array([1, 0, 1, 0, 1, -1], dtype="i1")
    report = evaluate(a, b)
    assert report["false_alarm_rate"] == report["recall"] == report["precision"] == 0.5
    assert report["excluded"] == 2
    assert evaluate(a[:1], b[1:2])["recall"] is None
    with pytest.raises(ValueError):
        evaluate(a, b[:1])


def test_invalid(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        Config(window=4)
    s = synthetic()
    with pytest.raises(ValueError):
        detect(s.bt[:1], s.valid)
    with pytest.raises(ValueError):
        goes(tmp_path)
    with pytest.raises(OSError):
        forest(tmp_path / "missing")
    s.lon[20, 20] = np.nan
    with pytest.raises(ValueError):
        export(s, detect(s.bt, s.valid), Config(), tmp_path)


def test_forest_flags(tmp_path: Path) -> None:
    path = tmp_path / "fixture.nc4"
    with h5py.File(path, "w") as f:
        f.attrs["sensor"] = np.bytes_("test")
        f.attrs["acquisition_time_start"] = np.bytes_("2025-01-01T00:00:00Z")
        f["bands"] = [b"L2", b"M0"]
        bt = np.full((20, 20, 2), 290, dtype="f4")
        bt[10, 8:13, 1] = 340
        f["brightness_temperature"] = bt
        f["brightness_temperature"].attrs["units"] = np.bytes_("K")
        f["lat"] = f["lon"] = np.zeros((20, 20))
        flags = np.zeros_like(bt, dtype="u2")
        flags[10, 8:11, 1] = [8, 32, 64]
        f["flags"] = flags
        f["flags"].attrs["flag_values"] = 2 ** np.arange(9)
        f["flags"].attrs["flag_meanings"] = np.bytes_(
            "OUTSIDE_BAND DEAD_PIXEL OUTSIDE_FRAME SATURATED NOISE CLOUD FIRE "
            "RADIOMETRIC_FAILURE DRIFTING_PIXEL"
        )
        f["brightness_temperature_uncertainty"] = np.zeros_like(bt)
        f["brightness_temperature_uncertainty"][10, 11, 0] = 3
    s = forest(path)
    scores = detect(s.bt, s.valid)
    assert np.isnan(scores[10, [8, 9, 11]]).all()
    assert scores[10, 10] == scores[10, 12] > 0
    with h5py.File(path, "r+") as f:
        f["bands"][:] = [b"M0", b"L2"]
    with pytest.raises(ValueError):
        forest(path)


def test_artifact() -> None:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256((root / "model.py").read_bytes()).hexdigest()
    assert digest in (root / "metadata.yaml").read_text()
    assert (
        digest
        == json.loads((root / "results/goes16/benchmark.json").read_text())["artifact_sha256"]
    )


def test_goes_calibration_and_alignment(tmp_path: Path) -> None:
    for band in (7, 14, 0):
        name = f"CMIPC-M6C{band:02}_test.nc" if band else "FDCC-test.nc"
        with h5py.File(tmp_path / name, "w") as f:
            f.attrs["platform_ID"] = np.bytes_("G16")
            f.attrs["time_coverage_start"] = np.bytes_("2024-01-01T00:00:00Z")
            for k in ("x", "y"):
                f[k] = [0, 1]
                f[k].attrs.update(scale_factor=0.000056, add_offset=0.0)
            f["goes_imager_projection"] = 0
            f["goes_imager_projection"].attrs.update(
                perspective_point_height=35786023.0, longitude_of_projection_origin=-75.0
            )
            f["DQF"] = [[0, 1], [2, 0]]
            f["band_id"] = [band]
            f["CMI"] = [[band, 0], [1, -1]]
            f["CMI"].attrs.update(
                valid_range=[0, 100], units=np.bytes_("K"), scale_factor=0.5, add_offset=290.0
            )
    s = goes(tmp_path)
    assert s.bt[:, 0, 0].tolist() == [297.0, 293.5]
    assert s.valid.sum() == 1 and s.lon[0, 0] == pytest.approx(-75.0)
    assert s.reference is not None and s.reference.tolist() == [[1, 0], [-1, 1]]
    with h5py.File(tmp_path / "FDCC-test.nc", "r+") as f:
        f["x"][0] = 3
    with pytest.raises(ValueError):
        goes(tmp_path)


def test_firms_review(tmp_path: Path) -> None:
    from predict import strongest_links

    scene = synthetic()
    scores = detect(scene.bt, scene.valid)
    assert not strongest_links(scene, scores)
    scene.sensor = "F002-IR1"
    scene.time = "2025-01-01T00:30:00+02:00"
    scores[45, 40] = 1
    scene.lon[45, 40] = -72.5
    scene.lat[45, 40] = 43.25
    links = strongest_links(scene, scores)
    assert "#m:advanced;d:2024-12-31;l:sta_detections," in links["firms_url"]
    assert "2024-12-25..2024-12-31,2024-12-31;" in links["firms_week_url"]
    assert links["firms_url"].endswith(";@-72.500000,43.250000,14.00z")
    export(scene, scores, Config(), tmp_path)
    points = json.loads((tmp_path / "hotspots.geojson").read_text())["features"]
    urls = [p["properties"]["firms_url"] for p in points]
    assert len(set(urls)) == 2 and links["firms_url"] in urls
    assert all(url in (tmp_path / "firms.md").read_text() for url in urls)
    scores[:] = np.nan
    assert not strongest_links(scene, scores)
    export(scene, scores, Config(), tmp_path)
    assert "https://" not in (tmp_path / "firms.md").read_text()


def test_nearest_distances() -> None:
    from evaluate import nearest_distances

    candidates = np.zeros((513, 2))
    candidates[-1] = [1, 0]
    reference = np.array([[0, 0], [1.001, 0]])
    forward, reverse = nearest_distances(candidates, reference)
    assert forward[0] == reverse[0] == 0
    assert forward[-1] == reverse[-1] == pytest.approx(111.32, abs=0.01)
    with pytest.raises(ValueError):
        nearest_distances(candidates, np.array([[0, 91]]))


def test_output_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from predict import main

    monkeypatch.setattr("sys.argv", ["predict.py", "--out", str(tmp_path)])
    main()
    assert json.loads((tmp_path / "report.json").read_text()) == json.loads(capsys.readouterr().out)
