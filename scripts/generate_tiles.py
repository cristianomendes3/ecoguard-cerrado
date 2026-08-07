import os
import logging
from typing import List, Tuple

import numpy as np
from rasterio.windows import Window
from rasterio.windows import transform as r_transform

# Importação do pipeline de dados padronizado
from data_ingestion import DataIngestionPipeline, set_global_seeds

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("TileGenerator")

# =====================================================================
# REQUISITO 1: BLACKLIST DOS CENÁRIOS DE TESTE (HOLD-OUT)
# =====================================================================
BLACKLIST_BBOXES = [
    [-45.50, -12.20, -45.45, -12.15],         # Cenário 1: Fazenda
    [-42.9575, -5.2550, -42.8575, -5.1550],   # Cenário 2: Desmatamento
    [-46.8603, -10.9095, -46.7603, -10.8095]  # Cenário 3: Reserva
]

def bbox_intersects(box1: List[float], box2: List[float]) -> bool:
    """Verifica se há intersecção espacial entre duas Bounding Boxes."""
    b1_minx, b1_miny, b1_maxx, b1_maxy = box1
    b2_minx, b2_miny, b2_maxx, b2_maxy = box2
    return not (b1_maxx < b2_minx or b1_minx > b2_maxx or b1_maxy < b2_miny or b1_miny > b2_maxy)

def is_blacklisted(alerta_bbox: List[float]) -> bool:
    """Valida se o alerta pertence à zona de exclusão (Hold-Out)."""
    for black_box in BLACKLIST_BBOXES:
        if bbox_intersects(alerta_bbox, black_box):
            return True
    return False

def expand_bbox_for_tiling(bbox: List[float], target_size_deg: float = 0.1) -> List[float]:
    """Expande a BBOX para garantir a captura de contexto ao redor do polígono."""
    min_lon, min_lat, max_lon, max_lat = bbox
    center_lon = (min_lon + max_lon) / 2.0
    center_lat = (min_lat + max_lat) / 2.0
    half_size = target_size_deg / 2.0
    return [
        center_lon - half_size,
        center_lat - half_size,
        center_lon + half_size,
        center_lat + half_size
    ]

# =====================================================================
# REQUISITOS 3 e 4: TILING DESLIZANTE E FILTRO DE QUALIDADE
# =====================================================================
def slice_and_save_tiles(
    pipeline: DataIngestionPipeline, 
    tensor: np.ndarray, 
    mask: np.ndarray, 
    original_transform, 
    crs, 
    base_id: str, 
    output_dir: str, 
    tile_size: int = 512
) -> int:
    """
    Fatia os tensores gigantes em lotes compatíveis com GPU, filtrando 
    áreas com excesso de NoData (fundo preto).
    """
    _, h, w = tensor.shape
    saved_count = 0

    for y in range(0, h - tile_size + 1, tile_size):
        for x in range(0, w - tile_size + 1, tile_size):
            
            tile_img = tensor[:, y:y+tile_size, x:x+tile_size]
            tile_mask = mask[:, y:y+tile_size, x:x+tile_size]
            
            # Avalia o canal 0 (Azul) para medir limite de NoData
            pixels_totais = tile_size * tile_size
            pixels_pretos = np.sum(tile_img[0] == 0.0)
            if pixels_pretos > (0.15 * pixels_totais):
                continue
                
            janela = Window(col_off=x, row_off=y, width=tile_size, height=tile_size)
            tile_transform = r_transform(janela, original_transform)
            
            id_tile = f"{base_id}_x{x}_y{y}"
            path_img = os.path.join(output_dir, "imagens", f"{id_tile}.tif")
            path_mask = os.path.join(output_dir, "mascaras", f"{id_tile}.tif")
            
            pipeline.save_tensor_to_tif(tile_img, tile_transform, crs, path_img)
            pipeline.save_tensor_to_tif(tile_mask, tile_transform, crs, path_mask)
            
            saved_count += 1
            
    return saved_count

# =====================================================================
# FLUXO PRINCIPAL: EARLY FUSION ESPAÇO-TEMPORAL
# =====================================================================
def main() -> None:
    set_global_seeds(42)
    pipeline = DataIngestionPipeline()
    
    OUTPUT_DIR = "dados/tiles_treino"
    os.makedirs(os.path.join(OUTPUT_DIR, "imagens"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "mascaras"), exist_ok=True)
    
    janela_atual = ("2026-01-01", "2026-06-30")
    janela_anterior = ("2025-01-01", "2025-06-30")
    
    logger.info("Buscando alertas de desmatamento no MapBiomas...")
    alertas = pipeline.query_mapbiomas_alerts(janela_atual, biome="CERRADO")
    
    tiles_gerados_total = 0
    MAX_ALERTAS = 250
    alertas_processados = 0
    
    for alerta in alertas:
        if alertas_processados >= MAX_ALERTAS:
            break
            
        bbox_original = alerta['bbox']
        
        if is_blacklisted(bbox_original):
            logger.warning(f"Alerta {alerta['id']} ignorado (Zona de Hold-Out / Blacklist).")
            continue
            
        bbox_expandida = expand_bbox_for_tiling(bbox_original)
        logger.info(f"Processando Alerta {alerta['id']} (Buscando T0 e T1)...")
        
        stac_item_atual = pipeline.fetch_sentinel_item(bbox_expandida, janela_atual)
        stac_item_anterior = pipeline.fetch_sentinel_item(bbox_expandida, janela_anterior)
        
        if stac_item_atual and stac_item_anterior:
            tensor_atual, transform_atual, crs_atual = pipeline.extract_spectral_tensor(stac_item_atual, bbox_expandida)
            tensor_anterior, transform_anterior, crs_anterior = pipeline.extract_spectral_tensor(stac_item_anterior, bbox_expandida)
            
            if tensor_atual is not None and tensor_anterior is not None:
                min_h = min(tensor_atual.shape[1], tensor_anterior.shape[1])
                min_w = min(tensor_atual.shape[2], tensor_anterior.shape[2])
                
                t_atual_recortado = tensor_atual[:, :min_h, :min_w]
                t_anterior_recortado = tensor_anterior[:, :min_h, :min_w]
                
                # Fusão Espaço-Temporal bruta (A engenharia refinada ocorre no Dataset)
                tensor_fusao = np.concatenate((t_anterior_recortado, t_atual_recortado), axis=0)
                num_canais = tensor_fusao.shape[0]
                
                mask_tensor = pipeline.generate_mask_tensor(janela_atual, transform_atual, (min_h, min_w), crs_atual)
                
                if mask_tensor is not None:
                    qtd_tiles = slice_and_save_tiles(
                        pipeline, tensor_fusao, mask_tensor, transform_atual, crs_atual, 
                        base_id=alerta['id'], output_dir=OUTPUT_DIR
                    )
                    logger.info(f" -> {qtd_tiles} tiles extraídos ({num_canais} canais brutos).")
                    tiles_gerados_total += qtd_tiles
                    alertas_processados += 1
                else:
                    logger.warning(f" -> Falha ao gerar máscara para {alerta['id']}.")
            else:
                 logger.warning(f" -> Tensores inválidos para o alerta {alerta['id']}.")
        else:
            logger.warning(f" -> Imagens limpas insuficientes em T0 ou T1 para o alerta {alerta['id']}.")
                    
    logger.info(f"=== SUCESSO! Geração concluída. Total de tiles extraídos: {tiles_gerados_total} ===")

if __name__ == "__main__":
    main()