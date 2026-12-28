"""End-to-end reporting tests with small synthetic recordings."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import benchmark, first_plot, plot_results
from ppg_hr.data import Subject


@pytest.fixture
def subject():
    t = np.arange(64 * 24) / 64
    return Subject(
        sid="S1",
        ppg=np.sin(2 * np.pi * 1.25 * t),
        acc=np.zeros((32 * 24, 3)),
        hr=np.full(9, 75.0),
        activity=np.repeat([1, 0, 7], 4 * 8),
    )


def test_all_methods_share_windows_and_rebuild_charts(tmp_path, monkeypatch, subject):
    # The accelerometer stops one hop early.
    subject.acc = subject.acc[:-64]
    monkeypatch.setattr(benchmark, "load_subject", lambda sid: subject)
    scores = benchmark.run(["S1"], benchmark.METHODS, oracle=True)
    for results in scores.values():
        assert results[0].n_windows == 8
        assert results[0].mae_oracle < 1
    benchmark.write_results(scores, tmp_path)
    assert json.loads((tmp_path / "tracking.json").read_text())[0]["sid"] == "S1"
    path = tmp_path / "benchmark.csv"
    ids, values = plot_results.load_pairs(path)
    assert ids == ["S1"]
    assert values.shape == (2, 1, 4)
    monkeypatch.setattr(sys, "argv", ["plot_results.py", str(path), "--out", str(tmp_path)])
    plot_results.main()
    for name in ("comparison", "subjects"):
        assert (tmp_path / f"{name}.png").read_bytes().startswith(b"\x89PNG")


def test_missing_conditions_are_null(tmp_path, monkeypatch, subject):
    subject.activity[:] = 1
    monkeypatch.setattr(benchmark, "load_subject", lambda sid: subject)
    scores = benchmark.run(["S1"], ["baseline"])
    benchmark.write_results(scores, tmp_path)
    row = json.loads((tmp_path / "baseline.json").read_text())[0]
    for key in ["mae_motion", "mae_transient", "mae_oracle"]:
        assert row[key] is None


def test_plot_keeps_transitions_out_of_rest(tmp_path, monkeypatch, capsys, subject):
    # Only transitions have error. Folding them into rest would inflate rest MAE.
    subject.hr[subject.window_activity() == 0] += 20
    monkeypatch.setattr(first_plot, "load_subject", lambda sid: subject)
    monkeypatch.setattr(first_plot, "FIGURES", tmp_path)
    monkeypatch.setattr(sys, "argv", ["first_plot.py", "--tracking", "--compare"])
    first_plot.main()
    output = " ".join(capsys.readouterr().out.split())
    assert output.count("rest 0.00 transient 20.00 motion 0.00") == 3
    assert (tmp_path / "S1_baseline_vs_truth_compare_tracking.png").is_file()


def test_smoothing_uses_only_observed_samples():
    for n in [4, 60]:
        np.testing.assert_allclose(first_plot.smooth(np.full(n, 5)), np.full(n, 5))


@pytest.mark.parametrize("problem", ["duplicate", "mismatched subjects", "windows", "missing"])
def test_reject_incomplete_comparison(problem, tmp_path):
    path = tmp_path / "scores.csv"
    rows = [["baseline", "S1", 10, 5, 5, 5, 5], ["tracking", "S1", 10, 4, 4, 4, 4]]
    if problem == "duplicate":
        rows.append(rows[0])
    elif problem == "mismatched subjects":
        rows[1][1] = "S2"
    elif problem == "windows":
        rows[1][2] = 9
    else:
        rows[1][-1] = ""
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "sid", "n_windows", "mae_overall", "mae_rest",
                         "mae_transient", "mae_motion"])
        writer.writerows(rows)
    with pytest.raises(ValueError):
        plot_results.load_pairs(path)


def test_readme_table_matches_full_benchmark():
    root = Path(__file__).resolve().parents[1]
    with (root / "docs" / "benchmark.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    readme = (root / "README.md").read_text().replace("**", "")
    table = [line for line in readme.splitlines() if line.startswith("| [")]
    methods = ["baseline", "accel", "tracking-acc", "tracking"]
    assert len(table) == len(methods)
    windows = {}
    for method, line in zip(methods, table):
        records = [r for r in rows if r["method"] == method]
        assert len(records) == 15
        assert {r["sid"] for r in records} == {f"S{i}" for i in range(1, 16)}
        for r in records:
            assert windows.setdefault(r["sid"], r["n_windows"]) == r["n_windows"]
        cells = [cell.strip() for cell in line.split("|")[2:-1]]
        expected = [np.mean([float(r["mae_" + key]) for r in records])
                    for key in plot_results.METRICS]
        assert cells == [f"{value:.2f}" for value in expected], method


def test_walking_example_uses_first_continuous_bout(subject):
    subject.hr = np.arange(70, 79)
    subject.window_activity = lambda: np.array([7, 0, 7, 7, 7, 0, 7, 7, 7])
    fig = first_plot.walking_example(subject, n_seconds=6)
    reference = fig.axes[0].lines[-1]
    np.testing.assert_array_equal(reference.get_ydata(), [72, 73, 74])
    first_plot.plt.close(fig)
    with pytest.raises(ValueError, match="walking bout"):
        first_plot.walking_example(subject)
