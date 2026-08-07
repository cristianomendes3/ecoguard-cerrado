import os
import sys
import logging
from typing import List, Dict

# Garante que a raiz do projeto seja vista pelo Python
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from shapely import wkt
from shapely.geometry import mapping

from scripts.processor import DataProcessor
from scripts.metrics import MetricsEvaluator

logging.getLogger('rasterio').setLevel(logging.WARNING)
logging.getLogger('botocore').setLevel(logging.WARNING)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

TEMPORAL_WINDOW = "2026-01-01/2026-06-30"

SCENARIOS = [
    {
        "id": "cenario_1_fazenda",
        "titulo": "Cenário 1: Fazenda Consolidada",
        "bbox": [-45.50, -12.20, -45.45, -12.15],
    },
    {
        "id": "cenario_2_desmatamento",
        "titulo": "Cenário 2: Desmatamento Recente",
        "bbox": [-42.9575, -5.2550, -42.8575, -5.1550],
    },
    {
        "id": "cenario_3_reserva",
        "titulo": "Cenário 3: Reserva Natural na Seca",
        "bbox": [-46.8603, -10.9095, -46.7603, -10.8095],
    }
]

def _bboxes_intersect(b1: List[float], b2: List[float]) -> bool:
    return not (b1[2] < b2[0] or b1[0] > b2[2] or b1[3] < b2[1] or b1[1] > b2[3])

def fetch_real_ground_truth(processor: DataProcessor, scenario_bbox: List[float], temporal_window: str) -> List[Dict]:
    start_date, end_date = temporal_window.split('/')
    alerts = processor.ingestor.query_mapbiomas_alerts((start_date, end_date), biome="CERRADO")
    
    geojson_features = []
    for alert in alerts:
        a_bbox = alert.get("bbox")
        if a_bbox and _bboxes_intersect(scenario_bbox, a_bbox):
            wkt_text = alert.get("geometry")
            if wkt_text:
                poligono_shapely = wkt.loads(wkt_text)
                geometria_geojson = mapping(poligono_shapely)
                geojson_features.append({
                    "type": "Feature",
                    "geometry": geometria_geojson,
                    "properties": {"id": alert.get("id")}
                })
    return geojson_features

def prepare_rgb_for_plot(tensor: np.ndarray) -> np.ndarray:
    rgb = np.dstack((tensor[2], tensor[1], tensor[0]))
    p2, p98 = np.percentile(rgb, (2, 98))
    return np.clip((rgb - p2) / (p98 - p2 + 1e-8), 0, 1)

def plot_scenario_results(rgb_img: np.ndarray, ndvi_map: np.ndarray, pred_mask: np.ndarray, target_mask: np.ndarray, title: str, metrics: Dict[str, float]) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(f"[BASELINE] {title} | IoU: {metrics['iou']:.1f}% | Acurácia: {metrics['acc']:.1f}%", fontsize=14, fontweight='bold')
    
    axes[0].imshow(rgb_img)
    axes[0].set_title("1. Visão Satélite (Sentinel-2)", fontsize=10)
    axes[0].axis("off")
    
    axes[1].imshow(ndvi_map, cmap='RdYlGn', vmin=-0.2, vmax=0.8)
    axes[1].set_title("2. Processamento NDVI Bruto", fontsize=10)
    axes[1].axis("off")
    
    cmap_pred = ListedColormap(['#FFF0F0', '#7C0A02']) 
    axes[2].imshow(pred_mask, cmap=cmap_pred, vmin=0, vmax=1)
    axes[2].set_title("3. Alerta do Baseline (Limiar)", fontsize=10)
    axes[2].axis("off")
    
    axes[3].imshow(target_mask, cmap='gray', vmin=0, vmax=1)
    axes[3].set_title("4. Gabarito Oficial (MapBiomas)", fontsize=10)
    axes[3].axis("off")
    
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    os.makedirs("utils/auditorias", exist_ok=True)
    nome_salvar = title.split(":")[0].replace(" ", "_").lower()
    plt.savefig(f"utils/auditorias/baseline_{nome_salvar}.png", dpi=300)
    plt.close()

def run_visual_stress_test() -> None:
    logger.info("=" * 60)
    logger.info("INICIANDO TESTE DE ESTRESSE: BASELINE NDVI")
    logger.info("=" * 60)

    processor = DataProcessor()
    
    for c in SCENARIOS:
        logger.info(f"Analisando [{c['titulo'].upper()}]")
        
        try:
            real_geojson_features = fetch_real_ground_truth(processor, c['bbox'], TEMPORAL_WINDOW)
            tiles, _ = processor.run_full_pipeline(
                bbox=c['bbox'], 
                datetime_range=TEMPORAL_WINDOW, 
                geojson_features=real_geojson_features
            )
            
            if not tiles:
                logger.warning("Falha ao extrair dados STAC. Pulando cenário.")
                continue
                
            best_tile = tiles[0]
            max_deforestation_pixels = 0
            
            for s_t, m_t in tiles:
                pixels_desmatados = m_t.sum()
                if pixels_desmatados > max_deforestation_pixels:
                    max_deforestation_pixels = pixels_desmatados
                    best_tile = (s_t, m_t)
            
            s_tile, m_tile = best_tile
            
            ndvi_tensor = MetricsEvaluator.calculate_ndvi(s_tile)
            pred_mask = (ndvi_tensor < 0.25).astype(np.uint8)
            
            acc = MetricsEvaluator.calculate_accuracy(pred_mask, m_tile) * 100
            iou = MetricsEvaluator.calculate_iou(pred_mask, m_tile) * 100
            metrics = {"acc": acc, "iou": iou}
            
            logger.info(f" -> Resultado: Acurácia: {acc:.1f}% | IoU: {iou:.1f}%")
            plot_scenario_results(prepare_rgb_for_plot(s_tile), ndvi_tensor, pred_mask, m_tile, c['titulo'], metrics)
            
        except Exception as e:
            logger.error(f"Falha crítica no cenário {c['id']}: {e}")

if __name__ == "__main__":
    run_visual_stress_test()