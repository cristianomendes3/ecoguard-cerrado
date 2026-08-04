import torch
import segmentation_models_pytorch as smp

def build_unet():
    """
    Constrói a U-Net com backbone ResNet34 adaptada para 4 canais.
    """
    model = smp.Unet(
        encoder_name="resnet34",        # Backbone robusto e eficiente para extração de features
        encoder_weights="imagenet",     # Pesos pré-treinados para acelerar o aprendizado
        in_channels=4,                  # NOSSA MODIFICAÇÃO: RGB + NIR
        classes=1,                      # Saída Binária: 1 = Desmatamento, 0 = Preservado
        activation="sigmoid"            # Retorna probabilidade de 0.0 a 1.0 por pixel
    )
    return model

def get_loss_function():
    """
    Retorna a função de perda configurada para lidar com desbalanceamento de classe.
    Usamos a Dice Loss, ideal para segmentação onde a classe alvo (desmatamento) é rara.
    """
    # mode="binary" pois estamos classificando apenas "desmatamento" vs "fundo"
    return smp.losses.DiceLoss(mode="binary")

def calculate_iou(pred, target, threshold=0.5):
    """
    Calcula a métrica Intersection over Union (IoU).
    """
    # Transforma as probabilidades em 0 ou 1 baseando-se no limiar de 50%
    pred_bin = (pred > threshold).float()

    # Achata os tensores de matrizes 2D para vetores 1D para facilitar o cálculo
    pred_flat = pred_bin.view(-1)
    target_flat = target.view(-1)

    # Calcula a interseção e a união
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection

    # Evita divisão por zero
    if union == 0:
        return torch.tensor(1.0)  # Se não há desmatamento nem previsão, IoU = 1.0

    return (intersection / union).item()  # Retorna o valor como float

if __name__ == "__main__":
    print("[MODELO] Inicializando Teste de Sanidade da Arquitetura...")

    # 1. Instanciando os componentes
    modelo = build_unet()
    criterio_loss = get_loss_function()

    # 2. Simulando a saída do nosso scripts/dataset.py: [Batch, Canais, Altura, Largura]
    dummy_input = torch.randn(2, 4, 256, 256) 
    dummy_target = torch.randint(0, 2, (2, 1, 256, 256)).float()

    print("-> Executando Forward Pass (inferência)...")

    # Desligamos o cálculo de gradientes para simular apenas a inferência
    with torch.no_grad():
        saida = modelo(dummy_input)
        loss_val = criterio_loss(saida, dummy_target)
        iou_val = calculate_iou(saida, dummy_target)

    print("-" * 50)
    print("VERIFICAÇÃO DE REQUISITOS DA ARQUITETURA")
    print("-" * 50)
    print(f"-> Formato de Entrada: {dummy_input.shape}")
    print(f"-> Formato de Saída:   {saida.shape} (Esperado: [2, 1, 256, 256])")
    print(f"-> Valor da Loss (Dice): {loss_val.item():.4f}")
    print(f"-> IoU Inicial (aleatório): {iou_val:.4f}")
    print("-" * 50)
    print("[SUCESSO] Arquitetura U-Net multicanal, Dice Loss e IoU configurados e validados.")