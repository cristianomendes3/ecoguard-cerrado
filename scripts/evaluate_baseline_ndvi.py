import logging
import numpy as np
from scripts.processor import DataProcessor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

NDVI_THRESHOLD = 0.25

def generate_pred_mask(spectral_tile: np.ndarray) -> np.ndarray:
    """
    Processa análises estáticas espectrais (Baseline NDVI).

    Args:
        spectral_tile (np.ndarray): Tensor multiespectral [Blue, Green, Red, NIR] (4, H, W).

    Returns:
        np.ndarray: Matriz binária bidimensional resultante da limiarização geométrica.
    """
    if spectral_tile.shape[0] < 4:
        raise ValueError(
            f"Falta de profundidade espectral. Shape obtido: {spectral_tile.shape}. "
            "Pelo menos 4 canais eram esperados."
        )

    red = spectral_tile[2].astype(np.float32)
    nir = spectral_tile[3].astype(np.float32)

    ndvi = (nir - red) / (nir + red + 1e-8)
    
    pred_mask = (ndvi < NDVI_THRESHOLD).astype(np.uint8)

    if not np.isin(pred_mask, [0, 1]).all():
        raise RuntimeError("Falha de cast: pred_mask contém ruídos numéricos além do escopo binário.")

    return pred_mask


def run_evaluation() -> np.ndarray:
    """
    Desencadeia a extração unitária STAC focada em um cenário piloto
    para validação isolada de regras do projeto.
    """
    processor = DataProcessor()

    bbox_pilot = [-45.21, -8.45, -45.15, -8.39]
    temporal_range = "2026-05-01/2026-06-01"

    logger.info("Iniciando avaliação Baseline isolada na coordenada piloto...")
    result = processor.run_full_pipeline(bbox_pilot, temporal_range, [])
    tiles, _ = result

    if not tiles:
        logger.warning("Fim do processo. Extração do lote indisponível na AWS.")
        return None

    spectral_tile, _ = tiles[0]
    pred_mask = generate_pred_mask(spectral_tile)

    logger.info(f"Inferência Baseline concluída. Matriz de saída dimensionada em: {pred_mask.shape}.")
    
    return pred_mask

if __name__ == "__main__":
    run_evaluation()