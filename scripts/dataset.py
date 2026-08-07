import os
from typing import Tuple

import torch
from torch.utils.data import Dataset
import numpy as np
import rasterio
import albumentations as A

class CerradoDataset(Dataset):
    """
    Dataset Customizado do PyTorch para Segmentação Espaço-Temporal.
    Realiza a engenharia de features (RGB Stretch + Z-Score Delta NDVI) em tempo real.
    """
    def __init__(self, image_dir: str, mask_dir: str, is_train: bool = True):
        self.image_dir = image_dir 
        self.mask_dir = mask_dir 
        self.is_train = is_train
        
        self.image_files = sorted([f for f in os.listdir(image_dir) if f.endswith('.tif')]) 
        self.mask_files = sorted([f for f in os.listdir(mask_dir) if f.endswith('.tif')]) 
        
        # Augmentation robusto apenas no conjunto de treino
        if self.is_train:
            self.transform = A.Compose([
                A.Resize(512, 512),
                A.HorizontalFlip(p=0.5), 
                A.VerticalFlip(p=0.5),   
                A.RandomRotate90(p=0.5)  
            ])
        else:
            self.transform = A.Compose([A.Resize(512, 512)])

    def __len__(self) -> int:
        return len(self.image_files) 

    def calculate_ndvi(self, red: np.ndarray, nir: np.ndarray) -> np.ndarray:
        """Calcula o Índice NDVI garantindo proteção contra divisão por zero."""
        return (nir - red) / (nir + red + 1e-8)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = os.path.join(self.image_dir, self.image_files[idx]) 
        mask_path = os.path.join(self.mask_dir, self.mask_files[idx]) 
        
        with rasterio.open(img_path) as src: 
            imagem_bruta = src.read().astype(np.float32)
            
        with rasterio.open(mask_path) as src: 
            mascara_bruta = src.read(1).astype(np.float32)
            
        if imagem_bruta.max() > 1.0:
            imagem_bruta = imagem_bruta / 10000.0

        # Mapeamento de canais: T1 (Ano do Alerta/2026) inicia no índice 4
        blue_t1, green_t1, red_t1 = imagem_bruta[4], imagem_bruta[5], imagem_bruta[6]
        
        # CORREÇÃO DE LUMINOSIDADE RGB:
        # Estiramento de contraste para evidenciar texturas de desmatamento à CNN.
        rgb_t1 = np.stack([red_t1, green_t1, blue_t1], axis=0) * 3.0
        rgb_t1 = np.clip(rgb_t1, 0.0, 1.0)
        
        # CÁLCULO DO DELTA NDVI (Temporalidade):
        red_t0, nir_t0 = imagem_bruta[2], imagem_bruta[3]
        nir_t1 = imagem_bruta[7]
        
        ndvi_t0 = self.calculate_ndvi(red_t0, nir_t0)
        ndvi_t1 = self.calculate_ndvi(red_t1, nir_t1)
        
        delta_ndvi_bruto = ndvi_t1 - ndvi_t0
        
        # Z-SCORE STANDARDIZATION:
        # Centraliza o Delta NDVI com média 0 e variância unitária, impedindo 
        # a saturação de pesos frente aos tensores RGB padronizados.
        delta_ndvi = (delta_ndvi_bruto - delta_ndvi_bruto.mean()) / (delta_ndvi_bruto.std() + 1e-8)

        # Fusão Final: RGB + Delta NDVI (Formato esperado pela U-Net ResNet34 modificado)
        tensor_fusion = np.concatenate([rgb_t1, np.expand_dims(delta_ndvi, axis=0)], axis=0)
        
        # Compatibilidade com Albumentations (H, W, C)
        tensor_fusion = np.transpose(tensor_fusion, (1, 2, 0))
        transformed = self.transform(image=tensor_fusion, mask=mascara_bruta)
        
        img_aug = transformed['image']
        mask_aug = transformed['mask']
        
        # Retorno para o padrão PyTorch (C, H, W)
        tensor_imagem = torch.tensor(np.transpose(img_aug, (2, 0, 1)), dtype=torch.float32)
        tensor_mascara = torch.tensor(mask_aug, dtype=torch.float32).unsqueeze(0)

        return tensor_imagem, tensor_mascara