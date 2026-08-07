import os
import sys
import logging

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

import torch
import numpy as np
import matplotlib.pyplot as plt
import albumentations as A

from scripts.data_ingestion import DataIngestionPipeline
from scripts.model import build_unet

logging.getLogger('rasterio').setLevel(logging.WARNING)
logging.getLogger('botocore').setLevel(logging.WARNING)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def calculate_ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    return (nir - red) / (nir + red + 1e-8)

def plot_audit(t0_rgb, t1_rgb, mask, prob_map, pred_bin, title):
    fig, axes = plt.subplots(1, 5, figsize=(25, 5))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    t0_rgb_vis = np.clip(np.transpose(t0_rgb, (1, 2, 0)) * 3.0, 0, 1)
    t1_rgb_vis = np.clip(np.transpose(t1_rgb, (1, 2, 0)) * 3.0, 0, 1)
    
    axes[0].imshow(t0_rgb_vis); axes[0].set_title("Antes (2025)"); axes[0].axis('off')
    axes[1].imshow(t1_rgb_vis); axes[1].set_title("Depois (2026)"); axes[1].axis('off')
    axes[2].imshow(mask, cmap='Reds', vmin=0, vmax=1); axes[2].set_title("Gabarito Oficial"); axes[2].axis('off')
    axes[3].imshow(prob_map, cmap='jet', vmin=0, vmax=1); axes[3].set_title("U-Net (Confiança)"); axes[3].axis('off')
    axes[4].imshow(pred_bin, cmap='viridis', vmin=0, vmax=1); axes[4].set_title("U-Net Predição (>0.35)"); axes[4].axis('off')
    
    plt.tight_layout()
    os.makedirs("utils/auditorias", exist_ok=True)
    nome_salvar = title.split(":")[0].replace(" ", "_").lower()
    plt.savefig(f"utils/auditorias/unet_stress_{nome_salvar}.png", dpi=300)
    plt.close()

def main():
    logger.info("=" * 60)
    logger.info("INICIANDO TESTE DE ESTRESSE: U-NET (RGB-T)")
    logger.info("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelo = build_unet().to(device)
    
    caminho_pesos = "utils/melhor_modelo_unet.pth"
    if os.path.exists(caminho_pesos):
        modelo.load_state_dict(torch.load(caminho_pesos, map_location=device))
    else:
        logger.error(f"Pesos não encontrados em {caminho_pesos}")
        return
        
    modelo.eval()
    pipeline = DataIngestionPipeline()
    
    cenarios = [
        {"id": "Falso Positivo", "titulo": "Cenário 1: Fazenda Consolidada", "bbox": [-45.50, -12.20, -45.45, -12.15]},
        {"id": "Desmatamento", "titulo": "Cenário 2: Desmatamento Recente", "bbox": [-42.9575, -5.2550, -42.8575, -5.1550]},
        {"id": "Reserva", "titulo": "Cenário 3: Reserva Natural na Seca", "bbox": [-46.8603, -10.9095, -46.7603, -10.8095]}
    ]
    
    janela_2025 = ("2025-01-01", "2025-06-30")
    janela_2026 = ("2026-01-01", "2026-06-30")
    
    resize = A.Compose([A.Resize(512, 512)])
    THRESHOLD = 0.35
    
    with torch.no_grad():
        for cenario in cenarios:
            logger.info(f"Analisando [{cenario['titulo'].upper()}]")
            
            item_t0 = pipeline.fetch_sentinel_item(cenario["bbox"], janela_2025)
            item_t1 = pipeline.fetch_sentinel_item(cenario["bbox"], janela_2026)
            
            if not item_t0 or not item_t1:
                logger.warning("Imagens não encontradas na AWS.")
                continue
                
            tensor_t0, trans_t0, crs_t0 = pipeline.extract_spectral_tensor(item_t0, cenario["bbox"])
            tensor_t1, trans_t1, crs_t1 = pipeline.extract_spectral_tensor(item_t1, cenario["bbox"])
            
            min_h = min(tensor_t0.shape[1], tensor_t1.shape[1])
            min_w = min(tensor_t0.shape[2], tensor_t1.shape[2])
            t0_crop = tensor_t0[:, :min_h, :min_w] / 10000.0
            t1_crop = tensor_t1[:, :min_h, :min_w] / 10000.0
            
            mask = pipeline.generate_mask_tensor(janela_2026, trans_t1, (min_h, min_w), crs_t1)
            
            blue_t1, green_t1, red_t1 = t1_crop[0], t1_crop[1], t1_crop[2]
            rgb_t1 = np.stack([red_t1, green_t1, blue_t1], axis=0) * 3.0
            rgb_t1 = np.clip(rgb_t1, 0.0, 1.0)
            
            red_t0, nir_t0 = t0_crop[2], t0_crop[3]
            nir_t1 = t1_crop[3]
            
            ndvi_t0 = calculate_ndvi(red_t0, nir_t0)
            ndvi_t1 = calculate_ndvi(red_t1, nir_t1)
            
            delta_ndvi_bruto = ndvi_t1 - ndvi_t0
            delta_ndvi = (delta_ndvi_bruto - delta_ndvi_bruto.mean()) / (delta_ndvi_bruto.std() + 1e-8)
            
            tensor_fusion = np.concatenate([rgb_t1, np.expand_dims(delta_ndvi, axis=0)], axis=0)
            tensor_fusion = np.transpose(tensor_fusion, (1, 2, 0))
            
            transformed = resize(image=tensor_fusion, mask=mask[0])
            img_final = torch.tensor(np.transpose(transformed['image'], (2, 0, 1)), dtype=torch.float32).unsqueeze(0).to(device)
            mask_final = transformed['mask']
            
            logits = modelo(img_final)
            prob_map = torch.sigmoid(logits).squeeze().cpu().numpy()
            pred_bin = (prob_map > THRESHOLD).astype(np.uint8)
            
            t0_rgb = A.Resize(512, 512)(image=np.transpose(t0_crop[:3][::-1], (1, 2, 0)))['image']
            t1_rgb = A.Resize(512, 512)(image=np.transpose(t1_crop[:3][::-1], (1, 2, 0)))['image']
            
            plot_audit(np.transpose(t0_rgb, (2, 0, 1)), np.transpose(t1_rgb, (2, 0, 1)), mask_final, prob_map, pred_bin, cenario['titulo'])
            logger.info(" -> Prancha espacial renderizada e salva com sucesso.")

if __name__ == "__main__":
    main()