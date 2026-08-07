import os
import warnings
import logging
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset
import mlflow

warnings.filterwarnings("ignore")

# Importações dos módulos refatorados
from dataset import CerradoDataset
from model import build_unet, get_loss_function, calculate_iou

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger("Trainer")

def train_epoch(modelo: torch.nn.Module, dataloader: DataLoader, otimizador: optim.Optimizer, criterio: torch.nn.Module, device: torch.device, accumulation_steps: int = 4):
    """
    Itera sobre o conjunto de treinamento utilizando Acumulação de Gradientes
    para simular lotes maiores sem estourar a VRAM da GPU.
    """
    modelo.train()
    epoch_loss = 0.0
    epoch_iou = 0.0 

    otimizador.zero_grad()

    for batch_idx, (imagens, mascaras) in enumerate(dataloader):
        imagens = imagens.to(device)
        
        if imagens.max() > 1.0:
            imagens = imagens / 10000.0
            
        mascaras = mascaras.to(device)

        previsoes = modelo(imagens)
        loss = criterio(previsoes, mascaras)
        
        # Normalização matemática da Loss no passo de acumulação
        loss = loss / accumulation_steps
        loss.backward()

        if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(dataloader):
            otimizador.step()
            otimizador.zero_grad()

        epoch_loss += (loss.item() * accumulation_steps)
        epoch_iou += calculate_iou(previsoes, mascaras)

    return epoch_loss / len(dataloader), epoch_iou / len(dataloader)


def eval_epoch(modelo: torch.nn.Module, dataloader: DataLoader, criterio: torch.nn.Module, device: torch.device):
    """Itera sobre o conjunto de validação sob modo de inferência (sem otimização)."""
    modelo.eval() 
    epoch_loss = 0.0
    epoch_iou = 0.0

    with torch.no_grad(): 
        for imagens, mascaras in dataloader:
            imagens = imagens.to(device)
            
            if imagens.max() > 1.0:
                imagens = imagens / 10000.0
                
            mascaras = mascaras.to(device)

            previsoes = modelo(imagens)
            loss = criterio(previsoes, mascaras)
            
            epoch_loss += loss.item()
            epoch_iou += calculate_iou(previsoes, mascaras)

    return epoch_loss / len(dataloader), epoch_iou / len(dataloader)


if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("[TRAIN] Iniciando Treinamento U-Net (Espaço-Temporal)")
    logger.info("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f" -> Dispositivo de Aceleração Detectado: {device}\n")
    
    PASTA_IMAGENS = "dados/tiles_treino/imagens"
    PASTA_MASCARAS = "dados/tiles_treino/mascaras"
    
    logger.info(" -> Carregando e alocando partições do Dataset Cerrado...")
    
    dataset_train_base = CerradoDataset(PASTA_IMAGENS, PASTA_MASCARAS, is_train=True)
    dataset_val_base = CerradoDataset(PASTA_IMAGENS, PASTA_MASCARAS, is_train=False)
    
    total_size = len(dataset_train_base)
    train_size = int(0.8 * total_size)
    val_size = total_size - train_size
    
    # Fixação de seed de divisão para consistência Hold-Out
    indices = torch.arange(total_size)
    train_idx, val_idx = random_split(indices, [train_size, val_size], generator=torch.Generator().manual_seed(42))
    
    dataset_train = Subset(dataset_train_base, train_idx.indices)
    dataset_val = Subset(dataset_val_base, val_idx.indices)
    
    train_loader = DataLoader(dataset_train, batch_size=4, shuffle=True)
    val_loader = DataLoader(dataset_val, batch_size=4, shuffle=False)
    
    logger.info(f" -> Partição final: {len(dataset_train)} tiles (Treino) | {len(dataset_val)} tiles (Validação)\n")
    
    modelo = build_unet().to(device)
    criterio = get_loss_function()
    
    otimizador = optim.Adam(modelo.parameters(), lr=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(otimizador, mode='max', factor=0.5, patience=8)

    os.makedirs("utils", exist_ok=True)

    EPOCHS = 100 
    PACIENCIA_ES = 15
    ACCUMULATION_STEPS = 4
    
    epocas_sem_melhora = 0
    melhor_val_iou = 0.0
    
    mlflow.set_experiment("EcoGuard-Cerrado-Producao")
    logger.info(f" -> Configuração de Épocas: {EPOCHS} (Batch Size Efetivo: {4 * ACCUMULATION_STEPS})\n")
    
    with mlflow.start_run(run_name="unet_resnet34_fase4_early_fusion_stable"):
        mlflow.log_params({
            "learning_rate": 1e-4, 
            "batch_size_base": 4,
            "accumulation_steps": ACCUMULATION_STEPS,
            "effective_batch_size": 4 * ACCUMULATION_STEPS,
            "pos_weight": 10.0,
            "arquitetura": "U-Net ResNet34 (RGB-Temporal Z-Score)",
            "train_size": len(dataset_train),
            "val_size": len(dataset_val),
            "epochs": EPOCHS,
            "early_stopping_patience": PACIENCIA_ES
        })
        
        for epoch in range(1, EPOCHS + 1):
            train_loss, train_iou = train_epoch(modelo, train_loader, otimizador, criterio, device, accumulation_steps=ACCUMULATION_STEPS)
            val_loss, val_iou = eval_epoch(modelo, val_loader, criterio, device)
            
            logger.info(f"   Época {epoch:02d}/{EPOCHS} | Train Loss: {train_loss:.4f} | Train IoU: {train_iou:.4f} | Val Loss: {val_loss:.4f} | Val IoU: {val_iou:.4f}")
            
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("train_iou", train_iou, step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)
            mlflow.log_metric("val_iou", val_iou, step=epoch)
            
            scheduler.step(val_iou)

            if val_iou > melhor_val_iou:
                melhor_val_iou = val_iou
                epocas_sem_melhora = 0 
                torch.save(modelo.state_dict(), "utils/melhor_modelo_unet.pth")
                logger.info("      [!] Novo recorde de IoU! Pesos salvos em 'utils/melhor_modelo_unet.pth'")
                mlflow.log_metric("best_val_iou", melhor_val_iou, step=epoch)
            else:
                epocas_sem_melhora += 1
                logger.info(f"      [-] Sem melhora. Paciência: {epocas_sem_melhora}/{PACIENCIA_ES}")

            if epocas_sem_melhora >= PACIENCIA_ES:
                logger.info(f"\n[EARLY STOPPING] Modelo estagnado. Treinamento interrompido na época {epoch}.")
                break
            
    logger.info("\n" + "=" * 60)
    logger.info("[SUCESSO] Treinamento Finalizado! Verifique o painel do MLflow.")
    logger.info("=" * 60)