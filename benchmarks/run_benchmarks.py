"""Run every benchmark and save the tables and figures.

    python benchmarks/run_benchmarks.py         (about 2 minutes)

Writes CSV files and figures to results/lab8/, and report/numbers.tex plus
report/tables/*.tex for the report. profiling_analysis.ipynb runs the same
functions step by step and explains the results.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks import export  # noqa: E402
from benchmarks import harness as H  # noqa: E402
from mosaic_generator import TileManager  # noqa: E402


def main() -> None:
    """Run all measurements in the same order as the notebook."""
    start = time.perf_counter()
    env = H.environment()
    print(env)
    images = H.test_images()
    t0 = time.perf_counter()
    lab8 = H.Lab8(TileManager())
    startup_ms = 1000 * (time.perf_counter() - t0)
    loops = H.Lab1Loops()

    t = {}
    # baseline comparison: Lab 1 loops against Lab 8 doing the same work
    t["timing_loops"] = H.summarize(H.time_configs({"Lab 1 loops": loops, "Lab 8": lab8.same_steps},
                                                   images), baseline="Lab 1 loops")
    print(H.timing_table(t["timing_loops"], H.CONFIGS).to_string(index=False))
    ladder = H.LoopStages(loops, lab8)
    t["stages_loops"] = H.stage_table(H.time_configs(ladder.impls(), images, H.REQUIRED),
                                      H.LOOP_STAGES)
    t["stage_check_loops"] = ladder.check(images)
    t["correctness_loops"] = H.correctness_loops(images, loops, lab8)

    # second comparison: the vectorized Lab 1 code (make_mosaic) against Lab 8
    t["timing"] = H.summarize(H.time_configs({"Lab 1": H.lab1_run, "Lab 8": lab8}, images))
    t["timing_mosaic_only"] = H.summarize(H.time_configs(
        {"Lab 1": H.lab1_run, "Lab 8": lab8.mosaic_only}, images, H.REQUIRED))
    t["cold_start"] = H.time_cold(images, lab8)
    t["request"] = H.summarize(H.time_configs(H.request_impls(lab8), images))
    stages = H.Stages(lab8.tiles)
    t["stages"] = H.stage_table(H.time_configs(stages.impls(), images, H.REQUIRED))
    t["stage_check"] = H.check_stages(stages, images)
    t["correctness"] = H.correctness(images, lab8)
    t["styles_exact"] = H.styles_exact(images, lab8)

    t["metrics"] = H.time_metrics(images, lab8)
    t["matchers_cells"], t["matchers_tiles"] = H.time_matchers(lab8, images[1024]["astronaut"])

    export.save_csvs(t, env)
    export.write_report_numbers(env, t, startup_ms)
    H.plot_matchers(t["matchers_cells"], t["matchers_tiles"], H.RESULTS / "fig_matchers.png")
    H.plot_examples(images, lab8, path=H.RESULTS / "fig_examples.png")
    print(f"vs loops: {t['correctness_loops']['identical'].sum()}/{len(t['correctness_loops'])} "
          f"bit-identical; vs vectorized: same tile {100 * t['correctness']['same_tile'].mean():.3f}%")
    print(f"done in {time.perf_counter() - start:.0f} s; results in {H.RESULTS}")


if __name__ == "__main__":
    main()
