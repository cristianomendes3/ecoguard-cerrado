import numpy as np
import rasterio
from rasterio.features import rasterize
from typing import List, Tuple, Dict, Any

class GeoProcessor:
    """
    Processador geométrico espacial. Responsável por rasterizar vetores 
    e preparar segmentos de matrizes (tiling) para arquiteturas de Deep Learning.
    """

    @staticmethod
    def create_mask_from_geojson(geometries: List[Dict], transform: rasterio.Affine, shape: Tuple[int, int]) -> np.ndarray:
        """
        Converte uma lista de características vetoriais em uma máscara binária.

        Args:
            geometries: Coleção de geometrias no formato GeoJSON ou Shapely.
            transform: Objeto rasterio.Affine contendo o posicionamento espacial.
            shape: Dimensões de saída desejadas (altura, largura).

        Returns:
            np.ndarray: Matriz binária (uint8) onde 1 representa presença de alvo (ex: desmatamento).
        """
        shapes = []
        for entry in geometries:
            if not entry:
                continue

            geom = entry.get("geometry", entry) if isinstance(entry, dict) else entry

            if not geom:
                continue

            shapes.append((geom, 1))

        if not shapes:
            return np.zeros(shape, dtype=np.uint8)

        mask = rasterize(
            shapes,
            out_shape=shape,
            transform=transform,
            fill=0,
            dtype=np.uint8
        )
        return mask

    @staticmethod
    def tile_data(scene: np.ndarray, mask: np.ndarray, tile_size: int = 256) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Segmenta cenas espectrais e suas respectivas máscaras em sub-lotes quadrados.

        Args:
            scene: Matriz multiespectral (Canais, Altura, Largura).
            mask: Matriz alvo binária (Altura, Largura).
            tile_size: Dimensão do quadrado de segmentação (padrão: 256).

        Raises:
            ValueError: Se houver divergência dimensional entre a cena e a máscara.

        Returns:
            List[Tuple]: Lista contendo tuplas de sub-lotes (Cena_Recorte, Mascara_Recorte).
        """
        _, h, w = scene.shape

        if mask.shape != (h, w):
            raise ValueError(
                f"Inconsistência geométrica detectada. Matriz espectral com formato "
                f"{(h, w)} colidiu com máscara de formato {mask.shape}."
            )

        tiles = []

        for i in range(0, h, tile_size):
            for j in range(0, w, tile_size):
                if i + tile_size <= h and j + tile_size <= w:
                    s_tile = scene[:, i:i+tile_size, j:j+tile_size]
                    m_tile = mask[i:i+tile_size, j:j+tile_size]
                    tiles.append((s_tile, m_tile))
        
        return tiles

    @staticmethod
    def analyze_class_balance(mask: np.ndarray) -> Dict[str, Any]:
        """
        Extrai estatísticas de distribuição de classes para calibração de Loss Functions.
        """
        total = mask.size
        deforested = np.sum(mask == 1)
        return {
            "total_pixels": total,
            "deforested_pixels": deforested,
            "ratio": deforested / total if total > 0 else 0.0
        }