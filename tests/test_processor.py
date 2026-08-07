import logging
from scripts.processor import DataProcessor

# Configuração de logger para testes
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def testar_pipeline_completo() -> None:
    """
    Testa a orquestração central do sistema (DataProcessor).
    Valida o fluxo encadeado de ingestão, rasterização geométrica 
    e recorte de matrizes (Tiling) em uma única chamada.
    """
    logger.info("Iniciando Teste de Integração: Orquestrador Principal")
    
    try:
        processor = DataProcessor()
        
        # BBOX piloto na região do Matopiba
        bbox_piloto = [-45.21, -8.45, -45.15, -8.39]
        janela_piloto = "2026-05-01/2026-06-01"
        
        logger.info(f"Executando run_full_pipeline na BBOX {bbox_piloto}...")
        
        # Executa o pipeline simulando ausência de polígonos de desmatamento (lista vazia)
        tiles, img_transform = processor.run_full_pipeline(bbox_piloto, janela_piloto, [])
        
        logger.info("[SUCESSO] Pipeline orquestrado sem falhas estruturais!")
        logger.info(f" -> Lotes (Tiles) gerados: {len(tiles)}")
        
        if len(tiles) > 0:
            tensor_cena, tensor_mascara = tiles[0]
            logger.info(f" -> Shape do Lote Espectral: {tensor_cena.shape}")
            logger.info(f" -> Shape do Lote da Máscara: {tensor_mascara.shape}")
            logger.info(f" -> Transformação Geográfica: {img_transform}")
        
    except Exception as e:
        logger.error(f"O pipeline falhou durante o teste de integração: {e}")

if __name__ == "__main__":
    testar_pipeline_completo()