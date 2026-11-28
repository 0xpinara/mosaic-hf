---
title: Image Mosaic Generator (Lab 8)
emoji: 🧩
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: 6.28.0
python_version: "3.12"
app_file: app.py
pinned: false
---

# Image Mosaic Generator (CS5130 Lab 8)

My Lab 1 mosaic generator, profiled, optimized and split into the package `mosaic_generator`. It makes the same mosaics as Lab 1, **28.3× faster than the Lab 1 loop version** (the baseline) at 512×512 px with a 32×32 grid, and 14.2× faster than my vectorized Lab 1 code.

**Live demo:** https://huggingface.co/spaces/piax0x/mosaic-lab8 (the Lab 1 version stays at https://huggingface.co/spaces/piax0x/mosaic-hf)
**Report:** [`report/Lab8_Report_Pinar_Aksoy.pdf`](report/Lab8_Report_Pinar_Aksoy.pdf) · **Profiling notebook:** [`profiling_analysis.ipynb`](profiling_analysis.ipynb)

## Results at a glance

**Baseline:** the loop version of my Lab 1 code (`mosaic_loops` in [`baseline/lab1_mosaic.py`](baseline/lab1_mosaic.py)), which I wrote for the Lab 1 speed comparison. Lab 1 already required vectorized grid code, so the course staff allowed this loop version as the Lab 8 baseline. It runs unchanged; for every cell it takes the mean color, finds the closest tile and copies it. Lab 8 is timed on exactly the same work (no color shift) and gives bit-identical mosaics.

The tables show the mean time per mosaic of 7 images × 5 runs in Photo tiles mode, on an Apple M3 (Python 3.13, NumPy 2.4, OpenCV 4.13):

| Image size | Grid size | Baseline time (s) | Lab 8 time (s) | Speedup |
|---|---|---|---|---|
| 256×256 | 16×16 | 0.00341 | 0.000174 | 19.6× |
| 512×512 | 32×32 | 0.01384 | 0.000489 | **28.3×** |
| 1024×1024 | 64×64 | 0.05541 | 0.001573 | 35.2× |

**Second comparison:** my vectorized Lab 1 code (`make_mosaic`, what the Lab 1 app ran). Here both sides run the full pipeline: mosaic with the color shift, resized original and segmented view.

| Image size | Grid size | Vectorized Lab 1 (s) | Lab 8 (s) | Speedup |
|---|---|---|---|---|
| 256×256 | 16×16 | 0.00303 | 0.000363 | 8.4× |
| 512×512 | 32×32 | 0.01190 | 0.000835 | 14.2× |
| 1024×1024 | 64×64 | 0.04921 | 0.002748 | 17.9× |

- **All 9 configurations:** 11.5× to 61.7× against the baseline, and 8.4× to 28.1× against the vectorized code ([figure](results/lab8/fig_time_speedup.png), [tables](results/lab8/)).
- **First request at a new grid size:** 10× to 18× faster. Lab 1 re-read its 7 photos; Lab 8 reads the tile files once, at startup.
- **Full web request** (mosaic + MSE + SSIM): 5.7× to 15.8× faster. SSIM itself is 5.7× faster, and its value differs from scikit-image by less than 1e-6.
- **Correctness:** against the baseline, **63 of 63 mosaics are bit-identical**. Against the vectorized code, the same tile in 100% of the cells, with pixels differing by at most 1 gray level (rounding in the color shift). The four drawn styles are bit-identical.
- **Tried and not kept:** running bands of cells on 2 or 4 threads (only 10–20% faster at 512/32), and five other exact nearest-neighbor searches, which were all slower than the k-d tree ([`benchmarks/tried_strategies.py`](benchmarks/tried_strategies.py), report Table A4).

![Time and speedup against the baseline](results/lab8/fig_time_speedup.png)

## Installation

```bash
git clone https://github.com/0xpinara/mosaic-hf.git
cd mosaic-hf
python -m venv .venv && source .venv/bin/activate      # Python 3.11 or newer
pip install -r requirements.txt                        # the package and the web app
pip install -r requirements-dev.txt                    # also: notebook, profiling, tests
```

The photo tiles are already in `tiles/`. To make them again from `examples/`, run `python scripts/build_tiles.py`.

## Usage

**Web app** (Gradio, as in Lab 1):

```bash
python app.py            # then open http://localhost:7860
```

The page opens with the first example. Upload an image or pick the grid size (8 to 128 tiles along the long side), the tile set (LEGO bricks, Flat colors, Dots, ASCII, Photo tiles) and the number of colors k, then click **Make mosaic**. The app shows the resized original, the segmented view and the mosaic, with MSE, SSIM and **the time of every step**. The examples are made once at startup, so clicking one is instant. The checkbox *Also time the Lab 1 code* runs the old code on the same input, for a side-by-side timing. For Photo tiles it times both the Lab 1 loop version (the baseline) against Lab 8 on the same work, and the vectorized Lab 1 code against the full Lab 8 pipeline. Both versions use tiles made at startup, so both are timed warm. On the live demo (Hugging Face ZeroGPU), every new mosaic uses a little of the visitor's daily ZeroGPU quota, and logged-in users get more.

**Python API** (the interface from the handout):

```python
from mosaic_generator import MosaicBuilder, TileManager, load_image

tile_manager = TileManager(tile_directory="tiles/")          # reads the tiles once
builder = MosaicBuilder(tile_manager, grid_size=(32, 32))    # 32x32 cells

input_image = load_image("examples/cat.jpg")                 # uint8 RGB array
mosaic = builder.create_mosaic(input_image)
similarity = builder.compute_similarity(input_image, mosaic) # {"mse": ..., "ssim": ...}
```

More options:

```python
result = builder.build(input_image, exclude="cat")   # leave out the tiles cut from cat.jpg
result.mosaic, result.segmented, result.labels       # images and the tile index per cell
result.timings                                       # seconds per step

MosaicBuilder(tile_manager, grid_size=(24, 40), style="lego", n_colors=12)   # drawn style
TileManager("tiles/", matcher="matmul")              # other matchers: "kdtree", "broadcast"
```

**Profiling and benchmarks:**

```bash
jupyter nbconvert --to notebook --execute --inplace profiling_analysis.ipynb   # ~1.5 min
python benchmarks/run_benchmarks.py     # same measurements without Jupyter (~1 min)
cd report && tectonic Lab8_Report_Pinar_Aksoy.tex    # the PDF uses the latest numbers
```

Both write the CSV files and figures to `results/lab8/`. They also write `report/numbers.tex` and `report/tables/`, so the report always shows the latest run.

**Tests:**

```bash
pytest          # 71 tests, ~2 s
```

The tests compare every optimized step, and the whole output, with plain NumPy or with the Lab 1 code. They also check the error handling and the API.

## How it works

1. **Load once.** `TileManager` reads the 592 tile files once. For each cell size, it makes the resized tiles, their mean colors (RGB and CIELAB) and a k-d tree once, and keeps them in an LRU cache. The web app makes all 14 cell sizes the grid slider allows at startup (about 0.5 s in total).
2. **Grid.** The image is center-cropped to whole cells. Every cell's mean color comes from one integral image (`cv2.integral`): one pass over the pixels, then 4 corner lookups per cell for all cells at once.
3. **Match.** Each cell color goes to the closest tile in CIELAB with `scipy.spatial.cKDTree`: about O(log P) checks per cell instead of P, using 4 threads from 1024 cells on. Tiles with exactly the same color are merged first, so they resolve like `argmin` in Lab 1.
4. **Place.** `tiles[labels]`, one transpose and one reshape build the mosaic, with no loop.
5. **Color shift.** Each photo tile moves 40% toward its cell color with saturating uint8 `cv2.add` / `cv2.subtract`. No float copies of the image are made.
6. **Segmented view** (made only when it is shown): nearest-neighbor resize of the cell colors, then the grid lines.
7. **Metrics.** MSE with `cv2.norm`. SSIM with OpenCV box filters: the same formula, window and border as `skimage.metrics.structural_similarity`, about 5.5× faster; each image is first shifted by its mean color, which keeps float32 within 1e-6 of scikit-image.

The drawn styles use the Lab 1 k-means palette (OpenCV, same settings) and the Lab 1 patterns, so they give exactly the same mosaics.

## Project structure

```
mosaic_generator/          the package
├── __init__.py            exports MosaicBuilder, TileManager (+ MosaicResult, TileSet, errors)
├── config.py              every constant: grid, tiles, k-means, SSIM, app settings
├── utils.py               errors, Stopwatch, RGB<->CIELAB, the three nearest-color matchers
├── image_processor.py     loading, resizing, cropping, grid operations (integral image, assembly)
├── tile_manager.py        TileManager (load, cache, features), PatternTiles (drawn styles)
├── mosaic_builder.py      MosaicBuilder: the pipeline, k-means palette, color shift
└── metrics.py             MSE, fast SSIM, scikit-image SSIM for checking
app.py                     Gradio web interface (UI only)
baseline/lab1_mosaic.py    the Lab 1 code, unchanged except one path (mosaic_loops = the baseline)
baseline/lab1_benchmark.py the Lab 1 benchmark script (results in results/lab1/)
benchmarks/                timing harness, report export, command-line benchmark, tried strategies
profiling_analysis.ipynb   Part 1 and 2: cProfile, line_profiler, bottlenecks, before/after
tests/test_mosaic.py       unit tests (pytest)
scripts/build_tiles.py     cuts examples/ into the 592 tiles in tiles/
scripts/deploy_space.py    uploads the app to a Hugging Face Space
scripts/make_zip.py        builds the submission ZIP in dist/
examples/                  the 7 test images (also the source of the tiles)
tiles/                     592 photo tiles, 64x64 px PNG (3.4 MB)
results/lab8/              benchmark tables (CSV), figures, profiler output
report/                    Lab 8 report (LaTeX and PDF), and the Lab 1 report
```

## Design

- **Single responsibility.** Each module has one job, and `app.py` only handles the interface.
- **Facade:** `MosaicBuilder` hides the other modules behind `build`, `create_mosaic` and `compute_similarity`.
- **Strategy:** the matchers `broadcast` (Lab 1), `matmul` and `kdtree` share one interface and can be chosen by name. The notebook compares them: the k-d tree barely slows down with more tiles, from 64 to 8192 tiles 0.49 → 0.59 ms. **Template method:** `NearestColor.query` removes duplicate colors and maps indices back, and each subclass only finds the nearest point.
- **Caching:** an LRU cache per cell size, and a lazy property for the segmented view.
- **Errors:** bad parameters raise `InvalidInputError` with the allowed range in the message; a missing tile folder raises `FileNotFoundError`; unreadable tile files are skipped with a warning (`TileManager.skipped`); `TileLoadError` is raised if no tile can be used; and cell sizes that would need too much memory (over 256 MiB of resized tiles) are refused before anything is allocated.
- **Docstrings:** every function has a description, typed parameters and a return value, and most have an example.

The web framework is still **Gradio**, as in Lab 1.

## Deployment

The demo runs on a public ZeroGPU Space (no login needed). Free accounts cannot host Gradio apps on CPU hardware; ZeroGPU works because `run` in `app.py` has the `@spaces.GPU` decorator it needs. To update it:

```bash
hf auth login                              # once, with a write token
python scripts/deploy_space.py --dry-run   # lists the 610 files (4.5 MB) it would upload
python scripts/deploy_space.py             # creates piax0x/mosaic-lab8 if needed and uploads the app
```

## Image credits

Five images come from the scikit-image sample data: astronaut (NASA, public domain), cat "Chelsea" (Stefan van der Walt, CC0), coffee (Rachel Michetti, CC0), rocket (SpaceX, public domain) and the Hubble eXtreme Deep Field (NASA, public domain). halo.jpg: "South Pole DC-3 Sundog" by Christopher Michel ([Flickr](https://www.flickr.com/photos/cmichel67/25461217877)), [CC BY-NC-ND 2.0](https://creativecommons.org/licenses/by-nc-nd/2.0/). stained_glass.jpg: the Glory Window in the Chapel of Thanksgiving, Dallas; the original photographer is unknown (a cropped copy appears in [this 2018 Word on Fire article](https://www.wordonfire.org/articles/wonder-filled-saints/)). All images are used here only for a non-commercial class project.
