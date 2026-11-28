"""Image mosaic generator (CS5130 Lab 8): the Lab 1 generator, profiled,
optimized and split into modules.

Example
-------
>>> from mosaic_generator import MosaicBuilder, TileManager, load_image
>>> input_image = load_image("examples/cat.jpg")
>>> tile_manager = TileManager(tile_directory="tiles/")
>>> builder = MosaicBuilder(tile_manager, grid_size=(32, 32))
>>> mosaic = builder.create_mosaic(input_image)
>>> similarity = builder.compute_similarity(input_image, mosaic)
>>> mosaic.shape, sorted(similarity)
((288, 448, 3), ['mse', 'ssim'])
"""

from .image_processor import load_image
from .mosaic_builder import MosaicBuilder, MosaicResult
from .tile_manager import PatternTiles, TileManager, TileSet
from .utils import InvalidInputError, MosaicError, TileLoadError

__all__ = [
    "MosaicBuilder", "MosaicResult", "TileManager", "TileSet", "PatternTiles",
    "load_image", "MosaicError", "InvalidInputError", "TileLoadError",
]
__version__ = "2.0.0"
