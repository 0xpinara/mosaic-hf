"""Configuration constants for the mosaic generator.

Every tunable number lives here, so the other modules have no magic values.
"""

from pathlib import Path

# --- paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TILE_DIR = PROJECT_ROOT / "tiles"          # photo tiles, made by scripts/build_tiles.py
EXAMPLES_DIR = PROJECT_ROOT / "examples"   # test images (also the source of the tiles)

# --- grid ------------------------------------------------------------------
DEFAULT_GRID_SIZE = (32, 32)   # (rows, cols): number of cells down and across
MAX_GRID_CELLS = 256           # upper limit for rows and for cols
MIN_CELL_PX = 2                # smallest cell side in pixels

# --- input images ----------------------------------------------------------
MAX_IMAGE_SIDE = 8192          # longer inputs are rejected (memory guard)
WORK_SIZE = 1024               # web app: long side of the working image (as in Lab 1)

# --- photo tiles -----------------------------------------------------------
TILE_SIZE = 64                 # tiles are stored and kept in memory at 64x64 px
TILE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
SOURCE_SEPARATOR = "__"        # "cat__02_05.png" was cut from the photo "cat"
TILE_CACHE_ENTRIES = 16        # resized tile sets kept in memory (LRU)
MAX_TILESET_BYTES = 256 * 2**20     # one resized tile set (592 tiles: cells up to about 380 px)
MAX_TILE_CACHE_BYTES = 512 * 2**20  # all cached tile sets together
COLOR_SHIFT = 0.4              # move each photo tile 40% toward its cell color

# --- tile styles -----------------------------------------------------------
PHOTO_TILES = "Photo tiles"
STYLES = ("LEGO bricks", "Flat colors", "Dots", "ASCII", PHOTO_TILES)
DEFAULT_STYLE = PHOTO_TILES
PATTERN_SIZE = 128             # drawn patterns are made at 128x128 px, then resized
ASCII_CHARS = " .:-=+*o#%@"    # sorted by ink at runtime
ASCII_INK_GAIN = 1.3           # characters are drawn 30% brighter than the cell color
ASCII_BACKGROUND = 0.12        # background keeps 12% of the cell color
DOT_BACKGROUND = 25            # gray level around each dot
LUMA_WEIGHTS = (0.299, 0.587, 0.114)   # brightness from RGB (ITU-R BT.601)
GRID_LINE_VALUE = 40           # gray level of the grid lines in the segmented view

# --- k-means palette (styles other than Photo tiles) -----------------------
DEFAULT_COLORS = 16
MIN_COLORS = 2
MAX_COLORS = 64
KMEANS_SAMPLE = 4096           # fit k-means on at most this many cells
KMEANS_ATTEMPTS = 3
KMEANS_MAX_ITER = 50
KMEANS_EPS = 0.1
RANDOM_SEED = 0

# --- color matching --------------------------------------------------------
DEFAULT_MATCHER = "kdtree"     # "kdtree", "matmul" or "broadcast"
PARALLEL_QUERY_MIN = 1024      # KD-tree queries use threads from this many cells on
QUERY_WORKERS = 4              # threads for large KD-tree queries (capped at the CPU count)

# --- metrics ---------------------------------------------------------------
SSIM_WINDOW = 7                # same default window as skimage.metrics.structural_similarity
SSIM_K1 = 0.01
SSIM_K2 = 0.03
DATA_RANGE = 255.0

# --- web app ---------------------------------------------------------------
APP_GRID_MIN, APP_GRID_MAX, APP_GRID_STEP = 8, 128, 8   # grid slider: cells along the long side
APP_DEFAULT_GRID = 32
EXAMPLE_MATCH_THRESHOLD = 15.0  # mean abs. difference of 32x32 thumbnails; copies are < 15
THUMBNAIL_SIZE = 32
