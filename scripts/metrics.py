import numpy as np

class MetricsEvaluator:
    """
    Avaliador estatístico de métricas de segmentação semântica e processamento de sinais.
    """
    
    @staticmethod
    def calculate_ndvi(tensor_scene: np.ndarray) -> np.ndarray:
        """
        Processa o Normalized Difference Vegetation Index (NDVI) com proteção numérica.
        
        Args:
            tensor_scene: Matriz onde o índice 2 é a banda Vermelha e o 3 a Infravermelha.
        Returns:
            np.ndarray: Matriz 2D contendo os índices de clorofila calculados.
        """
        red = tensor_scene[2].astype(np.float32)
        nir = tensor_scene[3].astype(np.float32)
        return (nir - red) / (nir + red + 1e-8)

    @staticmethod
    def calculate_iou(pred: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> float:
        """
        Calcula o Intersection over Union (IoU / Jaccard Index).
        
        Args:
            pred: Matriz de probabilidade bruta inferida pelo modelo.
            target: Matriz binária (Ground Truth).
            threshold: Limiar de confiança para transformação binária.
        """
        pred_binary = (pred > threshold).astype(np.uint8)
        target_binary = (target > 0.5).astype(np.uint8)
        
        intersection = np.logical_and(pred_binary, target_binary).sum()
        union = np.logical_or(pred_binary, target_binary).sum()
        
        if union == 0:
            return 1.0 if intersection == 0 else 0.0
            
        return float(intersection / union)

    @staticmethod
    def calculate_accuracy(pred: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> float:
        """
        Mede a acurácia global do posicionamento dos pixels na imagem.
        """
        pred_binary = (pred > threshold).astype(np.uint8)
        target_binary = (target > 0.5).astype(np.uint8)
        return float(np.mean(pred_binary == target_binary))