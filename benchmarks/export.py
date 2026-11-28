"""Write benchmark results as CSV files and as LaTeX for the report.

``report/numbers.tex`` holds one macro per number quoted in the report and
``report/tables/*.tex`` hold table rows, so the PDF always shows the
numbers of the last benchmark run.
"""

from __future__ import annotations

import json

import pandas as pd

from .harness import (LOOP_STAGES, LOOPS_COLOR, REQUIRED, RESULTS, ROOT, STAGES, VEC_COLOR,
                      plot_scaling, plot_stages, plot_time_speedup)

REPORT = ROOT / "report"


def _cfg(summary: pd.DataFrame, size: int, grid: int) -> pd.Series:
    """Row of a per-configuration table.

    Parameters
    ----------
    summary : pd.DataFrame
    size, grid : int

    Returns
    -------
    pd.Series
    """
    return summary[(summary["size"] == size) & (summary["grid"] == grid)].iloc[0]


def save_csvs(tables: dict[str, pd.DataFrame], env: dict[str, object]) -> None:
    """Save every table in results/lab8/ and the environment as JSON.

    Parameters
    ----------
    tables : dict of str to pd.DataFrame
        File stem to table.
    env : dict
    """
    RESULTS.mkdir(parents=True, exist_ok=True)
    for stem, table in tables.items():
        table.to_csv(RESULTS / f"{stem}.csv", index=False, float_format="%.6g")
    (RESULTS / "environment.json").write_text(json.dumps(env, indent=2) + "\n")


TABLE_STEMS = ("timing_loops", "timing", "timing_mosaic_only", "cold_start", "request",
               "stages_loops", "stages", "correctness_loops", "correctness", "metrics",
               "matchers_cells")


def write_report_numbers(env: dict[str, object], tables: dict[str, pd.DataFrame],
                         startup_ms: float) -> None:
    """Write report/numbers.tex, the table rows in report/tables/ and the figures.

    Parameters
    ----------
    env : dict
        From ``harness.environment``.
    tables : dict of str to pd.DataFrame
        The results, under the names in ``TABLE_STEMS``: ``timing_loops``
        (Lab 1 loops vs Lab 8, the baseline comparison), ``timing`` (Lab 1
        vectorized vs Lab 8), ``timing_mosaic_only``, ``cold_start``,
        ``request``, ``stages_loops``, ``stages``, ``correctness_loops``,
        ``correctness``, ``metrics`` and ``matchers_cells``.
    startup_ms : float
        Time to load the tile folder.
    """
    t = tables
    loops, vec, cold, request = t["timing_loops"], t["timing"], t["cold_start"], t["request"]
    small, main, large = (_cfg(loops, s, g) for s, g in REQUIRED)    # 256/16, 512/32, 1024/64
    best, worst = loops.loc[loops["speedup"].idxmax()], loops.loc[loops["speedup"].idxmin()]
    v_small, v_main, v_large = (_cfg(vec, s, g) for s, g in REQUIRED)
    cold_main = _cfg(cold, 512, 32)
    m1024 = t["metrics"][t["metrics"]["size"] == 1024].iloc[0]
    kd = t["matchers_cells"].pivot(index="cells", columns="method", values="query_ms")
    correct, same = t["correctness"], t["correctness_loops"]

    numbers = {
        "EnvCPU": env["cpu"], "EnvCores": env["cores"], "EnvOS": env["os"],
        "EnvPython": env["python"], "EnvNumpy": env["numpy"], "EnvOpenCV": env["opencv"],
        "EnvSciPy": env["scipy"], "EnvSkimage": env["scikit-image"],
        # baseline comparison: Lab 1 loops vs Lab 8 on the same work
        "BaseMainMs": f"{1000 * main.baseline_s:.2f}", "NewMainMs": f"{1000 * main.lab8_s:.3f}",
        "SpeedMain": f"{main.speedup:.1f}", "SpeedSmall": f"{small.speedup:.1f}",
        "SpeedLarge": f"{large.speedup:.1f}",
        "SpeedMax": f"{best.speedup:.1f}", "SpeedMaxCfg": f"{int(best['size'])}/{int(best['grid'])}",
        "SpeedMin": f"{worst.speedup:.1f}", "SpeedMinCfg": f"{int(worst['size'])}/{int(worst['grid'])}",
        "SpeedFineSmall": f"{_cfg(loops, 256, 64).speedup:.1f}",
        "SpeedFineMid": f"{_cfg(loops, 512, 64).speedup:.1f}",
        "SpeedFineLarge": f"{_cfg(loops, 1024, 64).speedup:.1f}",
        "GrowthBaseSmall": f"{_cfg(loops, 256, 64).baseline_s / _cfg(loops, 256, 16).baseline_s:.0f}",
        "GrowthNewSmall": f"{_cfg(loops, 256, 64).lab8_s / _cfg(loops, 256, 16).lab8_s:.1f}",
        "GrowthBaseLarge": f"{_cfg(loops, 1024, 64).baseline_s / _cfg(loops, 1024, 16).baseline_s:.1f}",
        "GrowthNewLarge": f"{_cfg(loops, 1024, 64).lab8_s / _cfg(loops, 1024, 16).lab8_s:.1f}",
        "LoopsIdentical": f"{int(same['identical'].sum())} of {len(same)}",
        "LoopsMaxDiff": f"{int(same['max_diff'].max())}",
        # second comparison: Lab 1 vectorized (make_mosaic) vs Lab 8 (build + segmented view)
        "VecBaseMainMs": f"{1000 * v_main.baseline_s:.2f}", "VecNewMainMs": f"{1000 * v_main.lab8_s:.3f}",
        "VecSpeedMain": f"{v_main.speedup:.1f}", "VecSpeedSmall": f"{v_small.speedup:.1f}",
        "VecSpeedLarge": f"{v_large.speedup:.1f}",
        "VecSpeedMin": f"{vec['speedup'].min():.1f}", "VecSpeedMax": f"{vec['speedup'].max():.1f}",
        "SpeedMainMosaicOnly": f"{_cfg(t['timing_mosaic_only'], 512, 32).speedup:.1f}",
        "NewMainMosaicOnlyMs": f"{1000 * _cfg(t['timing_mosaic_only'], 512, 32).lab8_s:.3f}",
        "ColdBaseMainMs": f"{1000 * cold_main.lab1_cold_s:.1f}",
        "ColdNewMainMs": f"{1000 * cold_main.lab8_cold_s:.2f}",
        "ColdSpeedMain": f"{cold_main.speedup:.0f}",
        "ColdSpeedMin": f"{cold['speedup'].min():.0f}", "ColdSpeedMax": f"{cold['speedup'].max():.0f}",
        "StartupMs": f"{startup_ms:.0f}",
        "RequestSpeedMain": f"{_cfg(request, 512, 32).speedup:.1f}",
        "RequestSpeedLarge": f"{_cfg(request, 1024, 64).speedup:.1f}",
        "RequestBaseLargeMs": f"{1000 * _cfg(request, 1024, 64).baseline_s:.0f}",
        "RequestNewLargeMs": f"{1000 * _cfg(request, 1024, 64).lab8_s:.1f}",
        "SsimSpeedLarge": f"{m1024.ssim_speedup:.1f}", "SsimSkimageLargeMs": f"{m1024.ssim_skimage_ms:.0f}",
        "SsimNewLargeMs": f"{m1024.ssim_lab8_ms:.1f}",
        "SsimMaxDiff": _power_of_ten_above(t["metrics"]["ssim_abs_diff"].max()),
        "MseSpeedLarge": f"{m1024.mse_speedup:.0f}",
        "SameTilePct": f"{100 * correct['same_tile'].mean():.3f}".rstrip("0").rstrip("."),
        "SamePixelMinPct": f"{100 * correct['same_pixels'].min():.2f}",
        "MosaicMseMean": f"{correct['mse'].mean():.4f}", "MosaicMseMax": f"{correct['mse'].max():.4f}",
        "MaxPixelDiff": f"{correct['max_diff'].max()}",
        "CorrectCount": f"{len(correct)}",
        "KdCellsMaxMs": f"{kd.loc[kd.index.max(), 'kdtree']:.2f}",
        "BroadcastCellsMaxMs": f"{kd.loc[kd.index.max(), 'broadcast']:.1f}",
        "MatmulCellsMaxMs": f"{kd.loc[kd.index.max(), 'matmul']:.2f}",
    }
    for prefix, stages in (("LStage", t["stages_loops"]), ("Stage", t["stages"])):
        rows = stages[(stages["size"] == 512) & (stages["grid"] == 32)].reset_index(drop=True)
        for k, row in rows.iterrows():
            letter = "ABCDEF"[k]
            numbers[f"{prefix}{letter}Ms"] = f"{row.ms:.2f}"
            numbers[f"{prefix}{letter}Step"] = "" if k == 0 else f"{row.step_speedup:.1f}"
            numbers[f"{prefix}{letter}Total"] = f"{row.total_speedup:.1f}"

    REPORT.mkdir(exist_ok=True)
    (RESULTS / "startup.json").write_text(json.dumps({"startup_ms": startup_ms}) + "\n")
    lines = ["% generated by benchmarks/export.py; do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{_tex(v)}}}" for k, v in numbers.items()]
    (REPORT / "numbers.tex").write_text("\n".join(lines) + "\n")

    out = REPORT / "tables"
    out.mkdir(exist_ok=True)
    all_configs = list(zip(loops["size"], loops["grid"]))
    (out / "timing_required.tex").write_text(_timing_rows(loops, REQUIRED))
    (out / "timing_all.tex").write_text(_timing_rows(loops, all_configs))
    (out / "timing_vec_required.tex").write_text(_timing_rows(vec, REQUIRED))
    (out / "timing_vec_all.tex").write_text(_timing_rows(vec, all_configs))
    (out / "timing_both.tex").write_text(_both_rows(loops, vec, all_configs))
    (out / "stages_loops.tex").write_text(_stage_rows(t["stages_loops"], LOOP_STAGES))
    (out / "stages.tex").write_text(_stage_rows(t["stages"], STAGES))
    (out / "cold_request.tex").write_text(_cold_request_rows(cold, request))
    write_profiler_excerpts()
    write_report_figures(tables)


def write_report_figures(tables: dict[str, pd.DataFrame]) -> None:
    """The report figures made from the timing tables.

    Parameters
    ----------
    tables : dict of str to pd.DataFrame
        Needs ``timing_loops``, ``timing``, ``stages_loops`` and ``stages``.
    """
    plot_time_speedup(tables["timing_loops"], RESULTS / "fig_time_speedup.png")
    plot_scaling(tables["timing_loops"], RESULTS / "fig_scaling.png")
    plot_time_speedup(tables["timing"], RESULTS / "fig_time_speedup_vec.png",
                      baseline="Lab 1 vectorized (make_mosaic)", color=VEC_COLOR, target=None)
    plot_stages(tables["stages_loops"], path=RESULTS / "fig_stages_loops.png", color=LOOPS_COLOR)
    plot_stages(tables["stages"], path=RESULTS / "fig_stages.png", color=VEC_COLOR)


def write_profiler_excerpts() -> None:
    """Short versions of the saved profiler outputs for the report.

    Reads results/lab8/cprofile_*.txt and lprun_*.txt (written by the
    notebook), shortens file paths, drops the notebook's own frames and
    keeps only the lines with timing data.
    """
    out = REPORT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("cprofile_loops", "cprofile_lab1_warm", "cprofile_lab1_cold", "cprofile_lab1_app",
                 "cprofile_lab8"):
        path = RESULTS / f"{name}.txt"
        if path.exists():
            (out / f"{name}.txt").write_text(_cprofile_excerpt(path.read_text()))
    keep = {"lprun_lab8": ("MosaicBuilder.build", "TileManager.match"),   # the rest is in
            "lprun_loops": ("mosaic_loops",), "lprun_lab1": ("classify",)}  # the notebook
    for name in ("lprun_loops", "lprun_lab1", "lprun_lab1_cold", "lprun_lab8"):
        path = RESULTS / f"{name}.txt"
        if path.exists():
            (out / f"{name}.txt").write_text(_lprun_excerpt(path.read_text(), keep.get(name)))


def _cprofile_excerpt(text: str, rows: int = 7) -> str:
    """Header, column names and the first ``rows`` function rows of a pstats table."""
    keep, body = [], False
    for line in text.splitlines():
        if "function calls" in line:
            keep.append(line.strip())
        elif line.strip().startswith("ncalls"):
            keep.append(line.rstrip())
            body = True
        elif body and line.strip():
            if any(noise in line for noise in ("interactiveshell", "builtins.exec", "<module>",
                                               "ipykernel", "harness.py")):
                continue
            keep.append(_short_path(line.rstrip()))
            if len(keep) >= rows + 2:
                break
    return "\n".join(keep) + "\n"


def _lprun_excerpt(text: str, functions: tuple[str, ...] | None = None) -> str:
    """Function names, column names and only the lines with timing data.

    Parameters
    ----------
    text : str
        Output of ``LineProfiler.print_stats``.
    functions : tuple of str, optional
        Keep only these functions (all by default).

    Returns
    -------
    str
    """
    import re

    timed = re.compile(r"^\s*\d+\s+\d+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+\S")
    blocks: list[list[str]] = []
    for line in text.splitlines():
        if line.startswith("Total time"):
            blocks.append([line.strip()])
        elif not blocks:
            continue
        elif line.startswith("Function"):
            blocks[-1].append(line.split(" at line")[0])
        elif line.strip().startswith("Line #"):
            blocks[-1].append(line.rstrip())
        elif timed.match(line):
            blocks[-1].append(re.sub(r"\s+#.*$", "", line.rstrip()))
    if functions:
        blocks = [b for b in blocks if any(b[1].endswith(f": {f}") for f in functions if len(b) > 1)]
    return "\n".join(line for block in blocks for line in block) + "\n"


def _short_path(line: str) -> str:
    """Replace long file paths in a profiler line with the file name."""
    import re

    return re.sub(r"/\S*/([\w.]+\.py)", r"\1", line)


def rebuild_from_results() -> None:
    """Rewrite report/numbers.tex, the table rows and the report figures from
    the CSV files in results/lab8/, without timing anything again."""
    env = json.loads((RESULTS / "environment.json").read_text())
    startup_ms = json.loads((RESULTS / "startup.json").read_text())["startup_ms"]
    tables = {stem: pd.read_csv(RESULTS / f"{stem}.csv") for stem in TABLE_STEMS}
    write_report_numbers(env, tables, startup_ms)


def write_tried_tables(table: pd.DataFrame) -> None:
    """Table rows for the strategies that did not beat the final version.

    Parameters
    ----------
    table : pd.DataFrame
        Written by benchmarks/tried_strategies.py.
    """
    out = REPORT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    bands = table[table["experiment"] == "bands"]
    lines = []
    for method in bands["method"].unique():
        cells = []
        for size, grid in REQUIRED:
            r = bands[(bands["method"] == method) & (bands["size"] == size) & (bands["grid"] == grid)].iloc[0]
            cells.append(f"{r.ms:.3f} ({r.speedup_vs_lab1:.1f}$\\times$)")
        lines.append(f"{_tex(method)} & " + " & ".join(cells) + " \\\\")
    (out / "tried_bands.tex").write_text("\n".join(lines) + "\n")
    match = table[table["experiment"] == "matching"]
    lines = []
    for method in match["method"].unique():
        m = match[match["method"] == method].set_index("size")
        same = str(m["same_output"].iloc[-1]).replace("% same tiles", "\\%")
        lines.append(f"{_tex(method)} & {m.loc[512, 'ms']:.3f} & {m.loc[1024, 'ms']:.3f} & {same} \\\\")
    (out / "tried_matching.tex").write_text("\n".join(lines) + "\n")


def _power_of_ten_above(value: float) -> str:
    """Smallest power of ten above a positive value, as LaTeX math (5.4e-8 -> '10^{-7}')."""
    import math

    return f"10^{{{math.floor(math.log10(value)) + 1}}}" if value > 0 else "0"


def _tex(value: object) -> str:
    """Escape the few LaTeX special characters that can appear in a value."""
    return str(value).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def _timing_rows(summary: pd.DataFrame, configs: list[tuple[int, int]]) -> str:
    """Table rows: image size & grid & baseline s & Lab 8 s & speedup."""
    rows = []
    for size, grid in configs:
        r = _cfg(summary, size, grid)
        rows.append(f"${size}\\times{size}$ & ${grid}\\times{grid}$ & {r.baseline_s:.5f} "
                    f"& {r.lab8_s:.6f} & {r.speedup:.1f}$\\times$ \\\\")
    return "\n".join(rows) + "\n"


def _both_rows(loops: pd.DataFrame, vec: pd.DataFrame, configs: list[tuple[int, int]]) -> str:
    """Table rows with both comparisons: loops vs Lab 8 (same work) and vectorized vs Lab 8 (ms)."""
    rows = []
    for size, grid in configs:
        a, b = _cfg(loops, size, grid), _cfg(vec, size, grid)
        rows.append(f"${size}\\times{size}$ & ${grid}\\times{grid}$ & {1000 * a.baseline_s:.2f} & "
                    f"{1000 * a.lab8_s:.3f} & {a.speedup:.1f}$\\times$ & {1000 * b.baseline_s:.2f} & "
                    f"{1000 * b.lab8_s:.3f} & {b.speedup:.1f}$\\times$ \\\\")
    return "\n".join(rows) + "\n"


def _stage_rows(stages: pd.DataFrame, names: tuple[str, ...]) -> str:
    """Table rows: stage & ms (step speedup) at the 3 required configurations & total at 512/32."""
    rows = []
    for k, name in enumerate(names):
        cells = []
        for size, grid in REQUIRED:
            r = stages[(stages["size"] == size) & (stages["grid"] == grid) & (stages["stage"] == name)].iloc[0]
            step = "" if k == 0 else f" ({r.step_speedup:.1f}$\\times$)"
            cells.append(f"{r.ms:.2f}{step}")
        total = stages[(stages["size"] == 512) & (stages["grid"] == 32) & (stages["stage"] == name)].iloc[0]
        rows.append(f"{_tex(name)} & " + " & ".join(cells) + f" & {total.total_speedup:.1f}$\\times$ \\\\")
    return "\n".join(rows) + "\n"


def _cold_request_rows(cold: pd.DataFrame, request: pd.DataFrame) -> str:
    """Table rows for the required configurations: cold start and full request (ms)."""
    rows = []
    for size, grid in REQUIRED:
        c, q = _cfg(cold, size, grid), _cfg(request, size, grid)
        rows.append(f"${size}\\times{size}$, ${grid}\\times{grid}$ & {1000 * c.lab1_cold_s:.1f} & "
                    f"{1000 * c.lab8_cold_s:.2f} & {c.speedup:.0f}$\\times$ & "
                    f"{1000 * q.baseline_s:.1f} & {1000 * q.lab8_s:.2f} & {q.speedup:.1f}$\\times$ \\\\")
    return "\n".join(rows) + "\n"
