import os
import sys
import logging

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

import torch
import numpy as np
import matplotlib.pyplot as plt
from shapely import wkt

from scripts.data_ingestion import DataIngestionPipeline
from scripts.model import build_unet

logging.getLogger('rasterio').setLevel(logging.WARNING)
logging.getLogger('botocore').setLevel(logging.WARNING)
logging.getLogger('requests').setLevel(logging.WARNING)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

THRESHOLD = 0.35

def calculate_ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    return (nir - red) / (nir + red + 1e-8)

def prepare_rgb_for_plot(tensor: np.ndarray) -> np.ndarray:
    rgb = np.dstack((tensor[2], tensor[1], tensor[0]))
    p2, p98 = np.percentile(rgb, (2, 98))
    return np.clip((rgb - p2) / (p98 - p2 + 1e-8), 0, 1)

def buscar_top_10_cenarios(pipeline: DataIngestionPipeline) -> list:
    logger.info("[CAÇADOR] Mapeando os 10 maiores desmatamentos consolidados do Cerrado...")
    janela_busca = ("2026-01-01", "2026-06-30")
    alertas = pipeline.query_mapbiomas_alerts(janela_busca, biome="CERRADO", max_pages=40)
    
    alertas_com_area = []
    centros_vistos = [] 
    
    for a in alertas:
        if a.get('geometry'):
            try:
                poligono = wkt.loads(a['geometry'])
                minx, miny, maxx, maxy = poligono.bounds
                cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
                
                if any(abs(cx - vx) < 0.05 and abs(cy - vy) < 0.05 for vx, vy in centros_vistos):
                    continue
                    
                centros_vistos.append((cx, cy))
                buffer = 0.03 
                bbox_ampla = [minx - buffer, miny - buffer, maxx + buffer, maxy + buffer]
                
                alertas_com_area.append({
                    "id": a['id'], "area": poligono.area, "bbox_ampla": bbox_ampla,
                    "stac_window_t1": "2026-01-01/2026-06-30", "stac_window_t0": "2025-01-01/2025-06-30"
                })
            except Exception:
                pass
                
    alertas_com_area.sort(key=lambda x: x["area"], reverse=True)
    return alertas_com_area[:10]

def plot_temporal_audit(t0_rgb, t1_rgb, mask, prob_map, pred_bin, title, filename_idx):
    fig, axes = plt.subplots(1, 5, figsize=(25, 5))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    axes[0].imshow(t0_rgb); axes[0].set_title("Antes (2025)"); axes[0].axis('off')
    axes[1].imshow(t1_rgb); axes[1].set_title("Depois (2026)"); axes[1].axis('off')
    axes[2].imshow(mask, cmap='Reds', vmin=0, vmax=1); axes[2].set_title("Gabarito (MapBiomas)"); axes[2].axis('off')
    axes[3].imshow(prob_map, cmap='jet', vmin=0, vmax=1); axes[3].set_title("U-Net (Heatmap)"); axes[3].axis('off')
    axes[4].imshow(pred_bin, cmap='viridis', vmin=0, vmax=1); axes[4].set_title(f"U-Net (> {THRESHOLD})"); axes[4].axis('off')
    
    plt.tight_layout()
    os.makedirs("utils/auditorias", exist_ok=True)
    plt.savefig(f"utils/auditorias/top10_{filename_idx}.png", dpi=300)
    plt.close()

def run_temporal_audit():
    logger.info("=" * 60)
    logger.info("INICIANDO AUDITORIA: TOP 10 ALERTAS NACIONAIS (RGB-T)")
    logger.info("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelo = build_unet().to(device)
    caminho_pesos = "utils/melhor_modelo_unet.pth"
    
    if os.path.exists(caminho_pesos):
        modelo.load_state_dict(torch.load(caminho_pesos, map_location=device))
    else:
        logger.error("Pesos não encontrados. Execute o treinamento primeiro.")
        return
        
    modelo.eval()
    pipeline = DataIngestionPipeline()
    janela_mapbiomas = ("2025-01-01", "2026-12-31")
    cenarios = buscar_top_10_cenarios(pipeline)
    
    for i, c in enumerate(cenarios):
        titulo = f"Top {i+1}: Alerta {c['id']}"
        logger.info(f"Processando [{titulo}]...")
        
        janela_t0, janela_t1 = tuple(c['stac_window_t0'].split('/')), tuple(c['stac_window_t1'].split('/'))
        bbox_ampla = c['bbox_ampla']
        
        item_t0 = pipeline.fetch_sentinel_item(bbox_ampla, janela_t0)
        item_t1 = pipeline.fetch_sentinel_item(bbox_ampla, janela_t1)
        
        if not item_t0 or not item_t1: continue
            
        t0_tensor, trans_t0, crs_t0 = pipeline.extract_spectral_tensor(item_t0, bbox_ampla)
        t1_tensor, trans_t1, crs_t1 = pipeline.extract_spectral_tensor(item_t1, bbox_ampla)
        
        if t0_tensor is None or t1_tensor is None: continue
            
        min_h, min_w = min(t0_tensor.shape[1], t1_tensor.shape[1]), min(t0_tensor.shape[2], t1_tensor.shape[2])
        t0_crop, t1_crop = t0_tensor[:, :min_h, :min_w] / 10000.0, t1_tensor[:, :min_h, :min_w] / 10000.0
        mask_gigante = pipeline.generate_mask_tensor(janela_mapbiomas, trans_t1, (min_h, min_w), crs_t1)
        
        best_y, best_x, max_def = 0, 0, 0
        tile_size = 512
        
        for y in range(0, min_h - tile_size + 1, tile_size // 2):
            for x in range(0, min_w - tile_size + 1, tile_size // 2):
                ativos = mask_gigante[0, y:y+tile_size, x:x+tile_size].sum()
                if ativos > max_def:
                    max_def, best_y, best_x = ativos, y, x
                    
        if max_def == 0: continue
            
        final_t0 = t0_crop[:, best_y:best_y+tile_size, best_x:best_x+tile_size]
        final_t1 = t1_crop[:, best_y:best_y+tile_size, best_x:best_x+tile_size]
        final_mask = mask_gigante[0, best_y:best_y+tile_size, best_x:best_x+tile_size]
        
        blue_t1, green_t1, red_t1 = final_t1[0], final_t1[1], final_t1[2]
        rgb_t1 = np.stack([red_t1, green_t1, blue_t1], axis=0) * 3.0
        rgb_t1 = np.clip(rgb_t1, 0.0, 1.0)
        
        red_t0, nir_t0 = final_t0[2], final_t0[3]
        nir_t1 = final_t1[3]
        
        ndvi_t0 = calculate_ndvi(red_t0, nir_t0)
        ndvi_t1 = calculate_ndvi(red_t1, nir_t1)
        
        delta_ndvi_bruto = ndvi_t1 - ndvi_t0
        delta_ndvi = (delta_ndvi_bruto - delta_ndvi_bruto.mean()) / (delta_ndvi_bruto.std() + 1e-8)
        
        tensor_fusion = np.concatenate([rgb_t1, np.expand_dims(delta_ndvi, axis=0)], axis=0)
        img_input = torch.tensor(tensor_fusion, dtype=torch.float32).unsqueeze(0).to(device)
        
        with torch.no_grad():
            prob_map = torch.sigmoid(modelo(img_input)).squeeze().cpu().numpy()
            
        pred_bin = (prob_map > THRESHOLD).astype(np.uint8)
        plot_temporal_audit(prepare_rgb_for_plot(final_t0), prepare_rgb_for_plot(final_t1), final_mask, prob_map, pred_bin, titulo, f"alerta_{c['id']}")

if __name__ == "__main__":
    run_temporal_audit()