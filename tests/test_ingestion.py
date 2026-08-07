import logging
from scripts.data_ingestion import DataIngestionPipeline

# Configuração de logger para testes
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def testar_ingestao() -> None:
    """
    Testa a integração fim-a-fim do pipeline de ingestão de dados.
    Verifica a comunicação com a API do MapBiomas, o resgate de coordenadas
    e a extração de matrizes multiespectrais do catálogo STAC (AWS).
    """
    logger.info("Iniciando Teste de Integração: Ingestão de Dados")
    pipeline = DataIngestionPipeline()

    # Define uma janela temporal simulada para a busca
    janela_teste = ("2026-05-01", "2026-05-31")
    logger.info(f"Consultando alertas no período: {janela_teste}")
    
    alertas = pipeline.query_mapbiomas_alerts(janela_teste, biome="CERRADO")

    if not alertas:
        logger.error("Falha no Teste: Nenhum alerta retornado pelo MapBiomas.")
        return

    alerta = alertas[0]
    logger.info(f"Alerta detectado: ID {alerta['id']} | BBOX: {alerta['bbox']}")

    logger.info("Iniciando busca do respectivo item STAC na AWS...")
    item = pipeline.fetch_sentinel_item(alerta['bbox'], "2026-05-01/2026-06-01")

    if not item:
        logger.error("Falha no Teste: Item STAC não localizado para as coordenadas informadas.")
        return

    tensor, tensor_transform, crs = pipeline.extract_spectral_tensor(item, alerta['bbox'])
    
    if tensor is not None:
        logger.info("[SUCESSO] Ingestão completada com êxito!")
        logger.info(f" -> Dimensões do Tensor: {tensor.shape}")
        logger.info(f" -> Matriz de Transformação: {tensor_transform}")
        logger.info(f" -> Sistema de Referência (CRS): {crs}")
    else:
        logger.error("Falha no Teste: Erro na extração da matriz espectral.")

if __name__ == "__main__":
    testar_ingestao()