"""Unit tests for the mosaic_generator package.

    pytest

The tests compare every optimized step with a plain NumPy version or with
the Lab 1 code (baseline/lab1_mosaic.py), check the error handling, and
check the public API from the lab handout.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

import lab1_mosaic as lab1
from mosaic_generator import (InvalidInputError, MosaicBuilder, TileLoadError, TileManager,
                              config, metrics)
from mosaic_generator.image_processor import (assemble_cells, cell_means, center_square,
                                              crop_to_grid, ensure_rgb, expand_cells,
                                              find_copy, fit_long_side, load_image, resize,
                                              split_cells, thumbnail)
from mosaic_generator.mosaic_builder import resolve_style, shift_toward
from mosaic_generator.utils import MATCHERS, as_grid_size, make_matcher, rgb_to_lab

RNG = np.random.default_rng(5130)
EXAMPLES = sorted(p.stem for p in config.EXAMPLES_DIR.glob("*.jpg"))


@pytest.fixture(scope="module")
def tiles() -> TileManager:
    """The real tile set, loaded once for all tests."""
    return TileManager(config.TILE_DIR)


def example_image(name: str = "astronaut", size: int = 256) -> np.ndarray:
    """A square test image from examples/ (same preparation as the benchmarks)."""
    return resize(center_square(load_image(config.EXAMPLES_DIR / f"{name}.jpg")), size, size)


def write_png(path, array: np.ndarray) -> None:
    """Save an RGB array as PNG."""
    Image.fromarray(array).save(path)


# --- grid operations: same result as plain NumPy, no loops ------------------

@pytest.mark.parametrize("shape,cell", [((64, 96, 3), (16, 16)), ((60, 45, 3), (20, 15)),
                                        ((7, 9, 3), (7, 3))])
def test_split_cells_equals_slicing(shape, cell):
    img = RNG.integers(0, 256, shape, dtype=np.uint8)
    ch, cw = cell
    expected = [img[r:r + ch, c:c + cw] for r in range(0, shape[0], ch)
                for c in range(0, shape[1], cw)]
    assert np.array_equal(split_cells(img, cell), np.array(expected))


@pytest.mark.parametrize("shape,cell", [((512, 512, 3), (16, 16)), ((90, 120, 3), (9, 12)),
                                        ((64, 64, 3), (64, 64)), ((40, 30, 3), (2, 3))])
def test_cell_means_equal_reshape_mean(shape, cell):
    img = RNG.integers(0, 256, shape, dtype=np.uint8)
    rows, cols = shape[0] // cell[0], shape[1] // cell[1]
    expected = img.reshape(rows, cell[0], cols, cell[1], 3).mean(axis=(1, 3))
    assert np.array_equal(cell_means(img, cell), expected)     # exact, not approximate


def test_cell_means_work_on_cropped_views():
    img = RNG.integers(0, 256, (100, 130, 3), dtype=np.uint8)
    view, cell = crop_to_grid(img, (8, 8))
    assert not view.flags.c_contiguous
    assert np.array_equal(cell_means(view, cell), cell_means(np.ascontiguousarray(view), cell))


def test_cell_means_reject_uneven_split():
    with pytest.raises(InvalidInputError, match="does not split"):
        cell_means(np.zeros((10, 10, 3), np.uint8), (3, 3))


def test_assemble_and_expand_cells():
    tiles = RNG.integers(0, 256, (5, 4, 6, 3), dtype=np.uint8)
    labels = RNG.integers(0, 5, (3, 7))
    out = assemble_cells(tiles, labels)
    assert out.shape == (12, 42, 3)
    for r in range(3):
        for c in range(7):
            assert np.array_equal(out[r * 4:(r + 1) * 4, c * 6:(c + 1) * 6], tiles[labels[r, c]])
    values = RNG.integers(-100, 100, (3, 7, 3)).astype(np.int16)
    assert np.array_equal(expand_cells(values, (4, 6)), values.repeat(4, 0).repeat(6, 1))


def test_crop_to_grid_is_centered_and_checks_size():
    img = np.arange(100 * 90 * 3, dtype=np.uint32).reshape(100, 90, 3).astype(np.uint8)
    view, cell = crop_to_grid(img, (8, 8))
    assert cell == (12, 11) and view.shape == (96, 88, 3)
    assert np.array_equal(view, img[2:98, 1:89])
    with pytest.raises(InvalidInputError, match="too fine"):
        crop_to_grid(img, (64, 64))


@pytest.mark.parametrize("shape", [(600, 800, 3), (800, 600, 3), (333, 1000, 3), (64, 64, 3)])
@pytest.mark.parametrize("cells", [8, 32, 128])
def test_fit_long_side_equals_lab1_preprocess(shape, cells):
    img = RNG.integers(0, 256, shape, dtype=np.uint8)
    work, (rows, cols) = fit_long_side(img, cells)
    expected, cell = lab1.preprocess(img, cells)
    assert np.array_equal(work, expected)
    assert (rows * cell, cols * cell) == work.shape[:2]


# --- input handling ---------------------------------------------------------

def test_ensure_rgb_converts_common_formats():
    gray = RNG.integers(0, 256, (5, 6), dtype=np.uint8)
    assert np.array_equal(ensure_rgb(gray), np.stack([gray] * 3, axis=-1))
    rgba = RNG.integers(0, 256, (5, 6, 4), dtype=np.uint8)
    assert np.array_equal(ensure_rgb(rgba), rgba[:, :, :3])
    assert ensure_rgb(np.ones((2, 2, 3), np.float32)).max() == 255
    assert ensure_rgb(np.full((2, 2), 65535, np.uint16)).max() == 255
    assert ensure_rgb(np.full((2, 2), -5, np.int32)).max() == 0
    with pytest.raises(InvalidInputError):
        ensure_rgb(np.zeros((4, 4, 2), np.uint8))
    with pytest.raises(InvalidInputError, match="empty"):
        ensure_rgb(np.zeros((0, 4, 3), np.uint8))


def test_load_image_puts_transparency_on_white(tmp_path):
    rgba = np.zeros((4, 4, 4), np.uint8)
    rgba[:2] = (255, 0, 0, 255)                        # top half opaque red, bottom transparent
    path = tmp_path / "alpha.png"
    Image.fromarray(rgba, "RGBA").save(path)
    rgb = load_image(path)
    assert rgb.shape == (4, 4, 3)
    assert (rgb[0, 0] == (255, 0, 0)).all() and (rgb[3, 3] == 255).all()


def test_load_image_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.png")
    bad = tmp_path / "not_an_image.png"
    bad.write_text("hello")
    with pytest.raises(InvalidInputError, match="cannot read"):
        load_image(bad)
    with pytest.raises(InvalidInputError, match="unsupported"):
        load_image(42)


def test_find_copy_recognizes_resized_example():
    refs = {n: thumbnail(load_image(config.EXAMPLES_DIR / f"{n}.jpg")) for n in EXAMPLES}
    cat = load_image(config.EXAMPLES_DIR / "cat.jpg")
    assert find_copy(resize(cat, 300, 200), refs) == "cat"
    assert find_copy(RNG.integers(0, 256, (50, 50, 3), dtype=np.uint8), refs) is None


# --- parameter checks -------------------------------------------------------

def test_as_grid_size():
    assert as_grid_size(32) == (32, 32)
    assert as_grid_size((16, 24)) == (16, 24)
    assert as_grid_size(np.int64(8)) == (8, 8)
    for bad in [0, (0, 4), (4,), "32", True, (2.5, 2), config.MAX_GRID_CELLS + 1]:
        with pytest.raises(InvalidInputError):
            as_grid_size(bad)


def test_builder_rejects_bad_parameters(tiles):
    cases = [
        (dict(style="mosaic"), "unknown style"),
        (dict(n_colors=1, style="lego"), "n_colors"),
        (dict(n_colors=999, style="lego"), "n_colors"),
        (dict(color_shift=1.5), "color_shift"),
        (dict(grid_size=(0, 3)), "grid_size"),
        (dict(matcher="annoy"), "unknown matcher"),
    ]
    for kwargs, message in cases:
        with pytest.raises(InvalidInputError, match=message):
            MosaicBuilder(tiles, **kwargs)
    with pytest.raises(InvalidInputError, match="needs a TileManager"):
        MosaicBuilder(None, style="Photo tiles")
    with pytest.raises(InvalidInputError, match="must be a TileManager"):
        MosaicBuilder("tiles/")


def test_builder_rejects_bad_images(tiles):
    builder = MosaicBuilder(tiles, grid_size=(32, 32))
    with pytest.raises(InvalidInputError, match="too fine"):
        builder.create_mosaic(np.zeros((40, 40, 3), np.uint8))
    with pytest.raises(InvalidInputError, match="NumPy array"):
        builder.create_mosaic("examples/cat.jpg")
    with pytest.raises(InvalidInputError, match="longest allowed side"):
        builder.create_mosaic(np.zeros((config.MAX_IMAGE_SIDE + 1, 8, 3), np.uint8))


def test_resolve_style_aliases():
    assert resolve_style("photo") == config.PHOTO_TILES
    assert resolve_style("lego bricks") == "LEGO bricks"
    assert resolve_style("ASCII") == "ASCII"


# --- color matching ---------------------------------------------------------

@pytest.mark.parametrize("n_points,n_queries", [(1, 10), (16, 300), (592, 4096)])
def test_all_matchers_find_the_same_nearest_color(n_points, n_queries):
    points = RNG.uniform([0, -80, -80], [100, 80, 80], (n_points, 3)).astype(np.float32)
    queries = RNG.uniform([0, -80, -80], [100, 80, 80], (n_queries, 3)).astype(np.float32)
    brute = np.linalg.norm(queries[:, None] - points[None], axis=2).argmin(axis=1)
    for name in MATCHERS:
        assert np.array_equal(make_matcher(points, name).query(queries), brute), name


def test_rgb_to_lab_known_colors():
    lab = rgb_to_lab(np.array([[255, 255, 255], [0, 0, 0]]))
    assert np.allclose(lab, [[100, 0, 0], [0, 0, 0]], atol=0.01)


# --- tile manager -----------------------------------------------------------

def test_tiles_load_once_and_match_lab1(tiles, monkeypatch):
    assert len(tiles) == 592 and tiles.skipped == []
    assert tiles.source_names == EXAMPLES
    monkeypatch.setattr(lab1, "SIZE", 1024)
    lab1_tiles, _, _ = lab1.photo_tiles(64)
    assert np.array_equal(tiles.images, lab1_tiles)            # pixel-identical tile set


def test_tile_sets_are_cached_and_read_only(tiles):
    first = tiles.tiles((16, 16))
    assert tiles.tiles((16, 16)) is first
    assert first.images.shape == (592, 16, 16, 3)
    with pytest.raises(ValueError):
        first.images[0, 0, 0, 0] = 0


def test_tile_cache_drops_least_recently_used(tmp_path):
    for i in range(3):
        write_png(tmp_path / f"t{i}.png", np.full((8, 8, 3), 80 * i, np.uint8))
    tm = TileManager(tmp_path, tile_size=8, cache_entries=2)
    a = tm.tiles((4, 4))
    tm.tiles((2, 2))
    tm.tiles((4, 4))                 # (4, 4) is now the most recent
    tm.tiles((3, 3))                 # drops (2, 2)
    assert tm.tiles((4, 4)) is a
    assert set(tm._sets) == {(4, 4), (3, 3)}


def test_exclusion_never_uses_the_source(tiles):
    colors = rgb_to_lab(RNG.uniform(0, 255, (2000, 3)))
    for name in EXAMPLES:
        found = tiles.match(colors, (16, 16), exclude=name)
        assert name not in set(tiles.sources[found])
    assert np.array_equal(tiles.match(colors, (16, 16), exclude="not-a-source"),
                          tiles.match(colors, (16, 16)))
    with pytest.raises(InvalidInputError, match="leaves no tiles"):
        tiles.match(colors, (16, 16), exclude=EXAMPLES)


def test_unreadable_tiles_are_skipped(tmp_path):
    write_png(tmp_path / "red__0.png", np.full((64, 64, 3), (255, 0, 0), np.uint8))
    write_png(tmp_path / "wide__0.png", np.full((40, 100, 3), 7, np.uint8))   # not square
    (tmp_path / "broken.png").write_bytes(b"\x89PNG not really")
    (tmp_path / "empty.jpg").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("ignored: not an image extension")
    tm = TileManager(tmp_path)
    assert len(tm) == 2 and tm.images.shape == (2, 64, 64, 3)
    assert sorted(name for name, _ in tm.skipped) == ["broken.png", "empty.jpg"]
    assert tm.source_names == ["red", "wide"]


def test_missing_or_empty_tile_folder(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        TileManager(tmp_path / "nope")
    with pytest.raises(TileLoadError, match="no usable tiles"):
        TileManager(tmp_path)


# --- mosaic builder ---------------------------------------------------------

def test_handout_example_usage(tiles):
    image = example_image(size=512)
    builder = MosaicBuilder(tiles, grid_size=(32, 32))
    mosaic = builder.create_mosaic(image)
    similarity = builder.compute_similarity(image, mosaic)
    assert mosaic.shape == (512, 512, 3) and mosaic.dtype == np.uint8
    assert set(similarity) == {"mse", "ssim"} and 0 < similarity["ssim"] < 1


@pytest.mark.parametrize("style", config.STYLES)
@pytest.mark.parametrize("size,grid", [(256, 16), (512, 32)])
def test_output_matches_lab1(tiles, monkeypatch, style, size, grid):
    """Same mosaic as the Lab 1 code. Photo tiles may differ by 1 (int16 rounding
    of the color shift); the drawn styles are bit-exact."""
    monkeypatch.setattr(lab1, "SIZE", size)
    for name in ("astronaut", "coffee"):
        img = example_image(name, size)
        original, segmented, mosaic = lab1.make_mosaic(img, grid, style, 16, exclude=f"{name}.jpg")
        result = MosaicBuilder(tiles, grid_size=grid, style=style).build(img, exclude=name)
        assert np.array_equal(result.original, original)
        assert np.array_equal(result.segmented, segmented)      # same tile in every cell
        if style == config.PHOTO_TILES:
            assert np.abs(result.mosaic.astype(int) - mosaic).max() <= 1
            assert np.mean(result.mosaic == mosaic) > 0.995
        else:
            assert np.array_equal(result.mosaic, mosaic)


def test_build_is_deterministic(tiles):
    img = example_image("cat", 256)
    for style in config.STYLES:
        builder = MosaicBuilder(tiles, grid_size=16, style=style)
        assert np.array_equal(builder.create_mosaic(img), builder.create_mosaic(img))


def test_no_color_shift_places_exact_tiles(tiles):
    img = example_image("rocket", 256)
    result = MosaicBuilder(tiles, grid_size=16, color_shift=0).build(img)
    placed = split_cells(result.mosaic, result.cell_shape)
    assert np.array_equal(placed, tiles.tiles(result.cell_shape).images[result.labels.ravel()])


def test_shift_toward_equals_clipped_sum():
    mosaic = RNG.integers(0, 256, (12, 20, 3), dtype=np.uint8)
    delta = RNG.uniform(-120, 120, (3, 5, 3))
    expected = np.clip(mosaic + np.rint(delta).repeat(4, 0).repeat(4, 1), 0, 255)
    assert np.array_equal(shift_toward(mosaic, delta, (4, 4)), expected)


def test_non_square_grid_and_odd_inputs(tiles):
    gray = RNG.integers(0, 256, (203, 301), dtype=np.uint8)
    result = MosaicBuilder(tiles, grid_size=(10, 20)).build(gray)
    assert result.grid_size == (10, 20) and result.cell_shape == (20, 15)
    assert result.mosaic.shape == result.original.shape == result.segmented.shape == (200, 300, 3)
    rgba = RNG.integers(0, 256, (64, 64, 4), dtype=np.uint8)
    assert MosaicBuilder(tiles, grid_size=8, style="dots").create_mosaic(rgba).shape == (64, 64, 3)


def test_timings_are_reported(tiles):
    photo = MosaicBuilder(tiles, grid_size=16).build(example_image())
    assert list(photo.timings) == ["grid", "tiles", "match", "assemble"]
    lego = MosaicBuilder(tiles, grid_size=16, style="lego").build(example_image())
    assert list(lego.timings) == ["grid", "palette", "match", "tiles", "assemble"]
    assert all(t >= 0 for t in lego.timings.values())


# --- metrics ----------------------------------------------------------------

@pytest.mark.parametrize("shape", [(64, 64, 3), (100, 37, 3), (50, 50)])
def test_ssim_equals_scikit_image(shape):
    a = RNG.integers(0, 256, shape, dtype=np.uint8)
    b = np.clip(a.astype(int) + RNG.integers(-60, 60, shape), 0, 255).astype(np.uint8)
    assert abs(metrics.ssim(a, b) - metrics.ssim_reference(a, b)) < 1e-6
    assert metrics.ssim(a, a) == pytest.approx(1.0)


def test_ssim_on_a_real_mosaic(tiles):
    img = example_image(size=512)
    mosaic = MosaicBuilder(tiles, grid_size=32).create_mosaic(img)
    assert abs(metrics.ssim(img, mosaic) - lab1.ssim(img, mosaic)) < 1e-6
    assert metrics.mse(img, mosaic) == pytest.approx(lab1.mse(img, mosaic), rel=1e-12)


def test_metric_errors():
    a = np.zeros((10, 10, 3), np.uint8)
    with pytest.raises(InvalidInputError, match="same shape"):
        metrics.mse(a, np.zeros((10, 11, 3), np.uint8))
    with pytest.raises(InvalidInputError, match="smaller than"):
        metrics.ssim(a[:5, :5], a[:5, :5])
    assert metrics.mse(a, a.astype(np.float32) + 2) == 4.0


# --- regression tests from the code review ---------------------------------

def test_expand_cells_is_exact_for_every_cell_size():
    """OpenCV's nearest resize rounds some cell borders down (49 px, 98 px, ...)."""
    values = RNG.integers(0, 256, (4, 6, 3), dtype=np.uint8)
    for size in [*range(1, 70), 98, 103, 107, 161, 187]:
        assert np.array_equal(expand_cells(values, (size, size)),
                              values.repeat(size, 0).repeat(size, 1)), size


def test_photo_mosaic_with_49_px_cells_matches_lab1(tiles, monkeypatch):
    img = example_image("astronaut", 784)                    # 16x16 grid -> 49 px cells
    monkeypatch.setattr(lab1, "SIZE", 784)
    expected = lab1.make_mosaic(img, 16, config.PHOTO_TILES, 16, exclude="astronaut.jpg")[2]
    result = MosaicBuilder(tiles, grid_size=16).create_mosaic(img, exclude="astronaut")
    assert np.abs(result.astype(int) - expected).max() <= 1


def test_same_steps_as_lab1_loop_version_are_bit_identical(tiles, monkeypatch):
    """The Lab 8 baseline: Lab 1 mosaic_loops (cell colors, matching, placement, no shift)."""
    for size, grid in [(256, 16), (512, 32)]:
        monkeypatch.setattr(lab1, "SIZE", size)
        for name in ("halo", "coffee"):
            img = example_image(name, size)
            im, cell = lab1.preprocess(img, grid)
            lab1_tiles, colors, source = lab1.photo_tiles(cell)
            keep = source != f"{name}.jpg"
            expected = lab1.mosaic_loops(im, cell, colors[keep], lab1_tiles[keep])
            result = MosaicBuilder(tiles, grid_size=grid, color_shift=0).create_mosaic(img, exclude=name)
            assert np.array_equal(result, expected)


def test_huge_cells_are_refused_before_allocating(tiles):
    with pytest.raises(InvalidInputError, match="MiB of resized tiles"):
        MosaicBuilder(tiles, grid_size=2).create_mosaic(np.zeros((1024, 1024, 3), np.uint8))


def test_one_cell_grid_works_for_drawn_styles():
    for style in ("lego", "flat", "dots", "ascii"):
        out = MosaicBuilder(None, grid_size=1, style=style).create_mosaic(np.full((4, 4, 3), 90, np.uint8))
        assert out.shape == (4, 4, 3)


def test_cell_means_of_very_large_images_are_exact():
    img = RNG.integers(0, 256, (2900, 2964, 3), dtype=np.uint8)       # int32 table could overflow
    expected = img.reshape(100, 29, 78, 38, 3).mean(axis=(1, 3))
    assert np.array_equal(cell_means(img, (29, 38)), expected)


def test_ssim_is_precise_on_bright_smooth_images():
    ramp = np.linspace(200, 255, 256)
    a = np.stack([np.tile(ramp, (256, 1))] * 3, axis=2).round().astype(np.uint8)
    b = np.roll(a, 3, axis=1)
    assert abs(metrics.ssim(a, b) - metrics.ssim_reference(a, b)) < 1e-6


def test_image_size_is_checked_before_conversion():
    huge = np.broadcast_to(np.zeros(3), (config.MAX_IMAGE_SIDE + 1, 3000, 3))   # no memory used
    with pytest.raises(InvalidInputError, match="longest allowed side"):
        MosaicBuilder(None, style="flat").create_mosaic(huge)


def test_load_image_handles_nan_and_png_transparency(tmp_path):
    a = np.full((4, 4), 0.5, np.float32)
    a[0, 0] = np.nan
    Image.fromarray(a, "F").save(tmp_path / "nan.tif")
    rgb = load_image(tmp_path / "nan.tif")
    assert rgb[0, 0, 0] == 0 and rgb[1, 1, 0] == 128            # NaN -> 0; 0.5 -> 128
    gray = Image.fromarray(np.full((4, 4), 40, np.uint8), "L")
    gray.save(tmp_path / "trns.png", transparency=40)          # gray 40 marked transparent
    assert (load_image(tmp_path / "trns.png") == 255).all()
