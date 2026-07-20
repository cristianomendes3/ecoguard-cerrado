import pystac_client
import rasterio
from rasterio.windows import from_bounds
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

# Configuração de logs para monitoramento do pipeline na nuvem
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataIngestionPipeline:
    def __init__(self, stac_url: str = "https://earth-search.aws.element84.com/v1"):
        """Inicializa a conexão com o catálogo STAC."""
        self.catalog = pystac_client.Client.open(stac_url)
        logger.info("[INGESTÃO] Conexão com STAC estabelecida.")

    def query_mapbiomas_alerts(self, date_range: Tuple[str, str]) -> List[Dict]:
        """
        Consulta alertas validados. 
        Implementação pronta para integração com API GraphQL.
        """
        # Em produção, este método processará a resposta real do MapBiomas
        return [{"id": "ALERT-2026-PI-001", "bbox": [-45.21, -8.45, -45.15, -8.39]}]

    def fetch_sentinel_item(self, bbox: List[float], dt: str, collection: str = "sentinel-2-l2a") -> Optional[dict]:
        """
        Busca o item mais recente no catálogo com tratamento de exceções.
        """
        try:
            search = self.catalog.search(
                collections=[collection],
                bbox=bbox,
                datetime=dt,
                query={"eo:cloud_cover": {"lt": 15}}
            )
            items = list(search.items())
            
            if not items:
                logger.warning(f"[STAC] Nenhuma cena encontrada para BBOX {bbox}")
                return None
                
            # Ordena por menos nuvens
            items.sort(key=lambda x: x.properties["eo:cloud_cover"])
            return items[0]
            
        except Exception as e:
            logger.error(f"[STAC] Erro crítico na requisição: {e}")
            return None

    def extract_spectral_tensor(
        self, item: dict, bbox: List[float], bands: List[str] = ['blue', 'green', 'red', 'nir']
    ) -> Tuple[np.ndarray, "rasterio.Affine"]:
        """
        Extrai o tensor espectral recortado ao bbox e retorna também o
        Affine transform correspondente a ESSE recorte (não da cena inteira).

        Isso é essencial: a máscara do MapBiomas (ground truth) precisa ser
        rasterizada usando o mesmo transform do recorte, senão os polígonos
        caem em pixels errados em relação ao tensor.
        """
        tensor_layers = []
        window_transform = None
        expected_shape = None

        try:
            from rasterio.warp import transform_bounds

            for band in bands:
                asset_key = band if band in item.assets else f"{band}-jp2"
                asset_href = item.assets[asset_key].href

                with rasterio.open(asset_href) as src:
                    # 1. Reprojeta o bbox (WGS84) para o CRS nativo da imagem (ex: UTM)
                    dst_crs = src.crs
                    new_bbox = transform_bounds("epsg:4326", dst_crs, *bbox)

                    # 2. Janela correspondente ao bbox, arredondada para pixels
                    # inteiros (garante shape consistente entre bandas)
                    window = from_bounds(*new_bbox, src.transform)
                    window = window.round_offsets().round_lengths()

                    data = src.read(1, window=window, boundless=True, fill_value=0)

                    if expected_shape is None:
                        expected_shape = data.shape
                    elif data.shape != expected_shape:
                        raise RuntimeError(
                            f"Banda {band} veio com shape {data.shape}, "
                            f"esperado {expected_shape}. Abortando para não corromper o tensor."
                        )

                    if data.size == 0:
                        raise RuntimeError(
                            f"Recorte vazio na banda {band} para BBOX {bbox}. "
                            "Não seguimos com fallback de cena inteira (quebraria o alinhamento)."
                        )

                    # Guarda o transform DO RECORTE (não do arquivo inteiro) —
                    # é isso que a rasterização da máscara precisa usar depois.
                    if window_transform is None:
                        window_transform = rasterio.windows.transform(window, src.transform)

                    tensor_layers.append(data.astype(np.float32))

            tensor = np.stack(tensor_layers, axis=0)
            return tensor, window_transform
        except Exception as e:
            logger.error(f"[RASTERIO] Falha: {e}")
            raise RuntimeError(f"Falha na montagem do tensor espectral: {e}")

# Exemplo de uso para validação do módulo
if __name__ == "__main__":
    pipeline = DataIngestionPipeline()
    alerta = pipeline.query_mapbiomas_alerts(("2026-05-01", "2026-05-31"))[0]
    
    item = pipeline.fetch_sentinel_item(alerta['bbox'], "2026-05-01/2026-06-01")
    
    if item:
        tensor, tensor_transform = pipeline.extract_spectral_tensor(item, alerta['bbox'])
        print(f"[SUCESSO] Tensor gerado: {tensor.shape}")
        print(f"[SUCESSO] Transform do recorte: {tensor_transform}")