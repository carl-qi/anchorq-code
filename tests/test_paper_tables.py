"""LIBERO reporting uses measured curves, complete tasks, and the original seed IDs."""

import csv
import importlib.util
import io
from pathlib import Path
import statistics

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "paper_tables.py"
spec = importlib.util.spec_from_file_location("libero_tables", SCRIPT)
tables = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tables)


def write_curves(directory, method="anchorq", suite="libero15", omit=None):
    path = directory / f"{suite}__{method}.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("method", "task_id", "seed", "decision", "success_rate", "kind", "run"))
        for task in tables.KNOWN_SUITES[suite]:
            for seed in range(4):
                if (task, seed) == omit:
                    continue
                run = f"{task}-{seed}"
                if method == "pi05_zeroshot":
                    writer.writerow((method, task, seed, "", 0.2, "constant", run))
                else:
                    for x in (24000, 26000):
                        writer.writerow((method, task, seed, x, (x - 24000) / 10000 + seed / 10, "curve", run))
    return path


def test_report_uses_four_real_seed_means_and_sample_sem(tmp_path, capsys):
    write_curves(tmp_path)
    write_curves(tmp_path, "pi05_zeroshot")
    tables.main(["--curves-dir", str(tmp_path), "--format", "csv"])
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    by_key = {(r["method"], int(r["env_steps"])): r for r in rows}
    trained = by_key["anchorq", 250000]
    assert float(trained["mean_pct"]) == 25
    assert float(trained["sem_pct"]) == round(statistics.stdev([10, 20, 30, 40]) / 2, 1)
    assert by_key["anchorq", 500000]["mean_pct"] == ""
    assert by_key["pi05_zeroshot", 500000]["mean_pct"] == "20.0"


@pytest.mark.parametrize("method", ["anchorq", "pi05_zeroshot"])
def test_one_missing_task_seed_leaves_cell_empty(tmp_path, method):
    write_curves(tmp_path, method, omit=("13", 3))
    runs = tables.load_curves(tmp_path)["libero15", method]
    assert tables.summarize(runs, tables.KNOWN_SUITES["libero15"], 250000) is None


def test_only_interpolate_between_evaluations_of_the_same_run():
    series = {2000: 0.2, 4000: 0.6}
    assert tables.rate_at(series, 2000) == 0.2
    assert tables.rate_at(series, 3000) == pytest.approx(0.4)
    assert tables.rate_at(series, 0) is None
    assert tables.rate_at(series, 4001) is None


@pytest.mark.parametrize(("row", "error"), [
    ("anchorq,13,0,28000,0.4,curve,second", "multiple runs"),
    ("anchorq,13,0,28000,0.4,curve,", "missing source run"),
    ("anchorq,13,0,26000,0.9,curve,13-0", "conflicting evaluations"),
    ("dsrl,13,0,26000,0.2,curve,13-0", "disagrees with filename"),
    ("anchorq,13,7,26000,0.2,curve,13-7", "unexpected task"),
    ("anchorq,13,0,26000,nan,curve,13-0", "fraction"),
    ("anchorq,13,0,-1,0.2,curve,13-0", "nonnegative"),
])
def test_invalid_export_reports_its_source(tmp_path, row, error):
    path = write_curves(tmp_path)
    with path.open("a") as stream:
        stream.write(row + "\n")
    with pytest.raises(ValueError, match=error) as exc:
        tables.load_curves(tmp_path)
    assert str(path) in str(exc.value)


def test_tables_only_accept_published_libero_splits(tmp_path, capsys):
    (tmp_path / "robotwin6__dsrl.csv").write_text("irrelevant\n")
    with pytest.raises(ValueError, match="No LIBERO curves"):
        tables.load_curves(tmp_path)
    write_curves(tmp_path, suite="hard10")
    assert set(tables.load_curves(tmp_path)) == {("hard10", "anchorq")}
    for flags in (["--table", "robotwin"], ["--suite", "robotwin6"], ["--best-runs-per-task", "4"], ["--rule", "bins"]):
        with pytest.raises(SystemExit) as exc:
            tables.main(["--curves-dir", str(tmp_path), *flags])
        assert exc.value.code == 2
    capsys.readouterr()
    tables.main(["--curves-dir", str(tmp_path)])
    assert "LIBERO Hard-10" in capsys.readouterr().out


@pytest.mark.parametrize("scale", ["30", "nan", ""])
def test_rejects_mislabeled_step_units(tmp_path, scale):
    (tmp_path / "libero15__dsrl.csv").write_text(
        "task_id,seed,decision,success_rate,kind,run,env_steps_per_decision\n"
        f"13,0,100,0.4,curve,run-13-0,{scale}\n"
    )
    with pytest.raises(ValueError, match="10 environment steps per decision"):
        tables.load_curves(tmp_path)


@pytest.mark.parametrize(("value", "expected"), [("250k", 250000), ("0.5M", 500000), ("0", 0), ("25_000", 25000)])
def test_parse_budget(value, expected):
    assert tables.parse_budget(value) == expected


def test_plot_and_latex_use_the_same_curves(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    write_curves(tmp_path)
    tables.main(["--curves-dir", str(tmp_path), "--format", "latex", "--plot", str(tmp_path)])
    assert "25.0" in capsys.readouterr().out
    assert (tmp_path / "table1_curves.png").stat().st_size > 0
