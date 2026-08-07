import numpy as np
import rasterio
from scripts.geo_processor import GeoProcessor


def _build_transform() -> rasterio.Affine:
    """Gera uma matriz de transformação afim fictícia para testes."""
    return rasterio.transform.from_origin(0, 10, 1, 1)


def test_create_mask_from_geojson_handles_empty_and_invalid_inputs():
    """
    Verifica a robustez do rasterizador contra entradas vazias, nulas
    ou corrompidas (Issue de resiliência de dados).
    """
    transform = _build_transform()

    # Cenário 1: Lista completamente vazia
    mask_empty = GeoProcessor.create_mask_from_geojson([], transform, (8, 8))
    assert mask_empty.shape == (8, 8), "A máscara deve respeitar o shape solicitado."
    assert mask_empty.dtype == np.uint8, "A máscara deve ser do tipo uint8."
    assert np.all(mask_empty == 0), "Uma entrada vazia deve gerar uma máscara zerada."

    # Cenário 2: Lista com elementos nulos ou malformados
    mask_invalid = GeoProcessor.create_mask_from_geojson([None, {}, []], transform, (8, 8))
    assert mask_invalid.shape == (8, 8), "A máscara deve respeitar o shape solicitado."
    assert mask_invalid.dtype == np.uint8, "A máscara deve ser do tipo uint8."
    assert np.all(mask_invalid == 0), "Entradas inválidas devem ser ignoradas com segurança."


def test_tile_data_rejects_shape_mismatches():
    """
    Garante que o orquestrador bloqueie imediatamente tentativas de realizar
    tiling em matrizes e máscaras com dimensões geográficas divergentes.
    """
    scene = np.zeros((4, 16, 16), dtype=np.float32)
    mask = np.zeros((8, 8), dtype=np.uint8) # Shape incorreto intencional

    try:
        GeoProcessor.tile_data(scene, mask, tile_size=8)
    except ValueError as exc:
        assert "shape" in str(exc).lower(), "A mensagem de erro deve explicitar a falha de shape."
    else:
        raise AssertionError("Esperava-se um ValueError devido à divergência de dimensões.")


def test_tile_data_generates_expected_full_tiles():
    """
    Valida a matemática do recorte de tiles (Sliding Window), garantindo
    que os blocos gerados possuam as dimensões estritas solicitadas.
    """
    scene = np.zeros((4, 16, 16), dtype=np.float32)
    mask = np.zeros((16, 16), dtype=np.uint8)

    tiles = GeoProcessor.tile_data(scene, mask, tile_size=8)

    assert len(tiles) == 4, "Uma cena 16x16 dividida em tiles de 8x8 deve gerar exatamente 4 recortes."
    assert tiles[0][0].shape == (4, 8, 8), "O tensor espectral do tile deve manter os canais e o tamanho do recorte."
    assert tiles[0][1].shape == (8, 8), "A máscara binária do tile deve ter o tamanho exato do recorte."

if __name__ == "__main__":
    # Permite execução direta no terminal para validação manual
    test_create_mask_from_geojson_handles_empty_and_invalid_inputs()
    test_tile_data_rejects_shape_mismatches()
    test_tile_data_generates_expected_full_tiles()
    print("[SUCESSO] Todos os testes geométricos passaram com êxito.")