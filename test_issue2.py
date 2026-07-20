import numpy as np
import rasterio
from src.geo_utils import GeoProcessor


def _build_transform():
    return rasterio.transform.from_origin(0, 10, 1, 1)


def test_create_mask_from_geojson_handles_empty_and_invalid_inputs():
    transform = _build_transform()

    mask = GeoProcessor.create_mask_from_geojson([], transform, (8, 8))
    assert mask.shape == (8, 8)
    assert mask.dtype == np.uint8
    assert np.all(mask == 0)

    mask = GeoProcessor.create_mask_from_geojson([None, {}, []], transform, (8, 8))
    assert mask.shape == (8, 8)
    assert mask.dtype == np.uint8
    assert np.all(mask == 0)


def test_tile_data_rejects_shape_mismatches():
    scene = np.zeros((4, 16, 16), dtype=np.float32)
    mask = np.zeros((8, 8), dtype=np.uint8)

    try:
        GeoProcessor.tile_data(scene, mask, tile_size=8)
    except ValueError as exc:
        assert "shape" in str(exc).lower()
    else:
        raise AssertionError("Expected ValueError for mismatched tensor and mask shapes")


def test_tile_data_generates_expected_full_tiles():
    scene = np.zeros((4, 16, 16), dtype=np.float32)
    mask = np.zeros((16, 16), dtype=np.uint8)

    tiles = GeoProcessor.tile_data(scene, mask, tile_size=8)

    assert len(tiles) == 4
    assert tiles[0][0].shape == (4, 8, 8)
    assert tiles[0][1].shape == (8, 8)
