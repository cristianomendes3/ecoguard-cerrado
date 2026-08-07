import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

class BCEDiceLoss(nn.Module):
    """
    Função de Custo Híbrida combinando Binary Cross-Entropy e Dice Loss.
    Mitiga o desbalanceamento intrínseco (poucos pixels de desmatamento).
    """
    def __init__(self, pos_weight_value: float = 10.0, weight_bce: float = 0.4, weight_dice: float = 0.6):
        super(BCEDiceLoss, self).__init__()
        
        if pos_weight_value is not None:
            pos_weight_tensor = torch.tensor([pos_weight_value])
            self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        else:
            self.bce = nn.BCEWithLogitsLoss()
            
        self.weight_bce = weight_bce
        self.weight_dice = weight_dice

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if hasattr(self.bce, 'pos_weight') and self.bce.pos_weight is not None:
            self.bce.pos_weight = self.bce.pos_weight.to(logits.device)
            
        bce_loss = self.bce(logits, targets)
        
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)
        
        smooth = 1e-6
        intersecao = (probs_flat * targets_flat).sum()
        dice_score = (2. * intersecao + smooth) / (probs_flat.sum() + targets_flat.sum() + smooth)
        
        return (self.weight_bce * bce_loss) + (self.weight_dice * (1.0 - dice_score))

def build_unet() -> smp.Unet:
    """Constrói a rede U-Net com backbone ResNet34 adaptado para 4 canais."""
    model = smp.Unet(
        encoder_name="resnet34",        
        encoder_weights="imagenet",     
        in_channels=4,                  # Modificação: 3 Canais RGB + 1 Canal Temporal
        classes=1,                      
        activation=None                 
    )
    return model

def get_loss_function() -> BCEDiceLoss:
    """Instancia a função de perda customizada do projeto."""
    return BCEDiceLoss(pos_weight_value=10.0, weight_bce=0.4, weight_dice=0.6)

def calculate_iou(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.35) -> float:
    """
    Calcula a métrica Intersection over Union (IoU) no limiar operacional da rede.
    """
    pred = torch.sigmoid(logits).view(-1)
    target = target.view(-1)
    
    pred_bin = (pred > threshold).float()
    intersection = (pred_bin * target).sum()
    union = pred_bin.sum() + target.sum() - intersection
    
    if union == 0: 
        return 1.0  
    return (intersection / union).item()