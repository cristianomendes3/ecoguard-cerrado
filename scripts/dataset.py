import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import rasterio
import torchvision.transforms as T  # <- NOVO

class CerradoDataset(Dataset):
    """
    Classe responsável por ler as matrizes espectrais e máscaras (.tif) do disco
    e transformá-las em tensores compatíveis com a arquitetura U-Net.
    """

    def __init__(self, image_dir: str, mask_dir: str, target_size=(512, 512)):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.target_size = target_size
        
        self.image_files = sorted([f for f in os.listdir(image_dir) if f.endswith('.tif')])
        self.mask_files = sorted([f for f in os.listdir(mask_dir) if f.endswith('.tif')])
        
        assert len(self.image_files) == len(self.mask_files), \
            f"Erro: {len(self.image_files)} imagens e {len(self.mask_files)} máscaras."

        # <- NOVO: Transformações para fixar o tamanho em 512x512
        self.resize_img = T.Resize(self.target_size, antialias=True)
        # Para a máscara, usamos Nearest Neighbor para manter apenas os valores 0 e 1 puros
        self.resize_mask = T.Resize(self.target_size, interpolation=T.InterpolationMode.NEAREST)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        mask_path = os.path.join(self.mask_dir, self.mask_files[idx])
        
        with rasterio.open(img_path) as src:
            imagem_bruta = src.read() 
            
        with rasterio.open(mask_path) as src:
            mascara_bruta = src.read()
            
        tensor_imagem = torch.tensor(imagem_bruta, dtype=torch.float32)
        tensor_mascara = torch.tensor(mascara_bruta, dtype=torch.float32)

        # <- NOVO: Aplica o redimensionamento antes da normalização
        tensor_imagem = self.resize_img(tensor_imagem)
        tensor_mascara = self.resize_mask(tensor_mascara)

        # Normalização da imagem para o intervalo [0, 1]
        tensor_imagem = tensor_imagem / 10000.0
        tensor_imagem = torch.clamp(tensor_imagem, 0.0, 1.0)

        return tensor_imagem, tensor_mascara

if __name__ == "__main__":
    PASTA_IMAGENS = "dados/cenarios_unet/imagens"
    PASTA_MASCARAS = "dados/cenarios_unet/mascaras"

    if os.path.exists(PASTA_IMAGENS) and len(os.listdir(PASTA_IMAGENS)) > 0:
        print("[DATASET] Iniciando Teste de Leitura do Disco...")
        
        dataset_teste = CerradoDataset(PASTA_IMAGENS, PASTA_MASCARAS)
        dataloader_teste = DataLoader(dataset_teste, batch_size=2, shuffle=True)
        
        batch_imagens, batch_mascaras = next(iter(dataloader_teste))
        
        print("-" * 50)
        print("VERIFICAÇÃO DO BATCH DE DADOS REAIS")
        print("-" * 50)
        print(f"-> Formato das Imagens: {batch_imagens.shape}")
        print(f"-> Formato das Máscaras: {batch_mascaras.shape}")
        print(f"-> Valor Mín/Máx: {batch_imagens.min():.2f} a {batch_imagens.max():.2f}")
        print("[SUCESSO] Lendo e empacotando arquivos .tif do disco corretamente!")
    else:
        print("Pastas vazias ou não encontradas.")