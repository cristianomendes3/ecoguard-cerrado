import logging

import numpy as np

from scripts.processor import DataProcessor


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

NDVI_THRESHOLD = 0.25


def generate_pred_mask(tile_scene):
    """
    Calcula o NDVI e gera uma máscara binária de predição.

    Args:
        tile_scene: Imagem multiespectral no formato
            (4, 256, 256), com os canais Blue, Green,
            Red e NIR, respectivamente.

    Returns:
        Matriz binária uint8 no formato (256, 256), em que:
        1 representa desmatamento e 0 representa preservação.
    """
    if tile_scene.shape != (4, 256, 256):
        raise ValueError(
            f"Shape inválido para o tile: {tile_scene.shape}. "
            "Era esperado (4, 256, 256)."
        )

    # A banda vermelha está no índice 2.
    red = tile_scene[2].astype(np.float32)

    # A banda infravermelha próxima está no índice 3.
    nir = tile_scene[3].astype(np.float32)

    # O valor 1e-8 evita divisão por zero em pixels vazios.
    ndvi = (nir - red) / (nir + red + 1e-8)

    # Valores abaixo do limiar representam desmatamento.
    pred_mask = (ndvi < NDVI_THRESHOLD).astype(np.uint8)

    if pred_mask.shape != (256, 256):
        raise RuntimeError(
            f"Shape inválido para pred_mask: {pred_mask.shape}. "
            "Era esperado (256, 256)."
        )

    if pred_mask.dtype != np.uint8:
        raise RuntimeError(
            f"Tipo inválido para pred_mask: {pred_mask.dtype}. "
            "Era esperado uint8."
        )

    if not np.isin(pred_mask, [0, 1]).all():
        raise RuntimeError(
            "pred_mask deve conter somente os valores 0 e 1."
        )

    return pred_mask


def run_evaluation():
    """
    Executa o pipeline e prepara a máscara binária
    para a etapa de avaliação.
    """
    processor = DataProcessor()

    bbox = [-45.21, -8.45, -45.15, -8.39]
    datetime_range = "2026-05-01/2026-06-01"

    result = processor.run_full_pipeline(
        bbox,
        datetime_range,
        [],
    )

    # O pipeline fornece os tiles e o transform geográfico.
    tiles, img_transform = result

    if not tiles:
        logger.warning(
            "O pipeline não retornou tiles para processamento."
        )
        return None

    # Cada item contém a imagem multiespectral e sua máscara alinhada.
    tile_scene, _ = tiles[0]

    pred_mask = generate_pred_mask(tile_scene)

    logger.info(
        "pred_mask gerada com sucesso: shape=%s, dtype=%s.",
        pred_mask.shape,
        pred_mask.dtype,
    )

    logger.info(
        "Transform geográfico recebido: %s",
        img_transform,
    )

    print("\nBaseline NDVI concluído com sucesso.")
    print(f"Shape de pred_mask: {pred_mask.shape}")
    print(f"Tipo de pred_mask: {pred_mask.dtype}")
    print("Valores possíveis: 0 e 1")

    # A máscara retornada poderá ser comparada posteriormente
    # com o gabarito oficial.
    return pred_mask


if __name__ == "__main__":
    run_evaluation()