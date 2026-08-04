import os
import warnings
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import mlflow

# Silencia avisos desnecessários no terminal (ex: rasterio ou boto3)
warnings.filterwarnings("ignore")

# Importando os módulos que criamos e validamos
from dataset import CerradoDataset
from model import build_unet, get_loss_function, calculate_iou

def train_epoch(modelo, dataloader, otimizador, criterio, device):
    """
    Executa uma época completa de treinamento (passa por todos os lotes)
    """
    modelo.train() # Coloca o modelo em modo de treinamento
    epoch_loss = 0.0
    epoch_iou = 0.0 

    for imagens, mascaras in dataloader:
        # Envia os dados para a GPU (se disponível) ou CPU
        imagens = imagens.to(device)
        mascaras = mascaras.to(device)

        # 1. Zerar os gradientes do lote anterior
        otimizador.zero_grad()

        # 2. Forward pass: O modelo tenta adivinhar onde há desmatamento
        previsoes = modelo(imagens)

        # 3. Calcula o erro (Loss) e a métrica de sucesso (IoU)
        loss = criterio(previsoes, mascaras)
        iou = calculate_iou(previsoes, mascaras)

        # 4. Backward pass: Calcula o quanto cada peso da rede deve mudar
        loss.backward()

        # 5. Otimização: Atualiza os pesos de fato
        otimizador.step()

        epoch_loss += loss.item()
        epoch_iou += iou

    # Retorna a média da Loss e IoU para a época
    return epoch_loss / len(dataloader), epoch_iou / len(dataloader)

if __name__ == "__main__":
    print("=" * 50)
    print("[TRAIN] Iniciando Treinamento com Dados Reais")
    print("=" * 50)
    
    # Define automaticamente se vai usar Placa de Vídeo ou Processador
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"-> Dispositivo detectado: {device}\n")
    
    # 1. Apontando para os dados reais no disco
    PASTA_IMAGENS = "dados/cenarios_unet/imagens"
    PASTA_MASCARAS = "dados/cenarios_unet/mascaras"
    
    print("-> Carregando o Dataset Cerrado...")
    dataset = CerradoDataset(PASTA_IMAGENS, PASTA_MASCARAS)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
    print(f"-> Total de lotes (batches) por época: {len(dataloader)}\n")
    
    # 2. Instanciando Arquitetura e Otimizador
    modelo = build_unet().to(device)
    criterio = get_loss_function()
    otimizador = optim.Adam(modelo.parameters(), lr=1e-4)
    
    # 3. Configurando o rastreamento do MLflow
    mlflow.set_experiment("EcoGuard-Cerrado-Baseline")
    
    print("-> Executando 2 épocas de treinamento...")
    
    # O bloco 'with' garante que a sessão do MLflow feche corretamente ao final
    with mlflow.start_run(run_name="treino_dados_reais_v1"):
        
        # Registra as configurações (Hiperparâmetros)
        mlflow.log_param("learning_rate", 1e-4)
        mlflow.log_param("batch_size", 2)
        mlflow.log_param("arquitetura", "U-Net ResNet34 (4 Canais)")
        mlflow.log_param("tamanho_dataset", len(dataset))
        
        for epoch in range(1, 3):
            loss_media, iou_medio = train_epoch(modelo, dataloader, otimizador, criterio, device)
            
            print(f"   Época {epoch}/2 | Loss: {loss_media:.4f} | IoU: {iou_medio:.4f}")
            
            # Registra os resultados no MLflow a cada época
            mlflow.log_metric("train_loss", loss_media, step=epoch)
            mlflow.log_metric("train_iou", iou_medio, step=epoch)
            
    print("\n" + "=" * 50)
    print("[SUCESSO] Pipeline completo! Modelo treinou e exportou logs para o MLflow.")
    print("=" * 50)