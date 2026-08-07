from scripts.data_ingestion import DataIngestionPipeline
from scripts.geo_processor import GeoProcessor
import logging
import pyproj
from shapely.geometry import shape, mapping
from shapely.ops import transform

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataProcessor:
    """
    Orquestrador de Fluxo de Dados (Pipeline Orchestrator).
    Acopla o processo de ingestão STAC com o tratamento geométrico local.
    """
    def __init__(self):
        self.ingestor = DataIngestionPipeline()
        self.processor = GeoProcessor()
        logger.info("[ORQUESTRADOR] Unidade de processamento principal inicializada.")

    def run_full_pipeline(self, bbox: list, datetime_range: str, geojson_features: list) -> tuple:
        """
        Executa a sequência de extração, alinhamento e recorte.

        Processo:
        1. Consulta o catálogo da AWS e extrai a imagem na BBOX estrita.
        2. Reprojeta vetores geográficos (EPSG:4326) para o plano nativo (UTM) da cena.
        3. Rasteriza a máscara de Ground Truth.
        4. Aplica rotinas de Tiling para divisão em lotes.

        Returns:
            Tuple: (Lista de Tiles [Imagem, Máscara], Transform Geográfico do Recorte)
        """
        item = self.ingestor.fetch_sentinel_item(bbox, datetime_range)
        if not item:
            logger.warning(f"Abordagem interrompida. BBOX {bbox} não rendeu retornos da AWS.")
            return [], None

        tensor, img_transform, img_crs = self.ingestor.extract_spectral_tensor(item, bbox)
        
        if tensor is None:
            return [], None

        project = pyproj.Transformer.from_crs("EPSG:4326", img_crs, always_xy=True).transform
        reprojected_features = []
        
        for feat in geojson_features:
            geom = shape(feat["geometry"])
            geom_proj = transform(project, geom)
            feat_proj = dict(feat) 
            feat_proj["geometry"] = mapping(geom_proj)
            reprojected_features.append(feat_proj)

        mask = self.processor.create_mask_from_geojson(
            reprojected_features, img_transform, (tensor.shape[1], tensor.shape[2])
        )

        tiles = self.processor.tile_data(tensor, mask, tile_size=256)

        logger.info(f"[ORQUESTRADOR] Sucesso na extração. Total gerado: {len(tiles)} recortes alinhados.")
        return tiles, img_transform