import os
import random
import logging
import json
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
import warnings

# Configuração de loggers de terceiros para reduzir a verbosidade do terminal
logging.getLogger("rasterio").setLevel(logging.ERROR)
logging.getLogger("botocore").setLevel(logging.ERROR)
logging.getLogger("requests").setLevel(logging.WARNING)

# Supressão de avisos de depreciação de bibliotecas internas
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Carregamento seguro de variáveis de ambiente
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def set_global_seeds(seed: int = 42) -> None:
    """
    Padroniza a semente aleatória global para garantir a reprodutibilidade dos experimentos.

    Args:
        seed (int): Valor da semente a ser fixada (padrão: 42).
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        logger.info(f"[SEED] Aleatoriedade (random, numpy, torch) travada com seed={seed}.")
    except ImportError:
        logger.info(f"[SEED] Aleatoriedade (random, numpy) travada com seed={seed} (PyTorch não detectado).")


class DataIngestionPipeline:
    """
    Gerenciador de ingestão de dados integrando a API v2 do MapBiomas Alerta (GraphQL)
    e os catálogos STAC da AWS (Earth Search).
    """

    def __init__(
        self,
        mapbiomas_api_url: str = "https://plataforma.alerta.mapbiomas.org/api/v2/graphql",
        mapbiomas_api_token: Optional[str] = None,
        mapbiomas_email: Optional[str] = None,
        mapbiomas_password: Optional[str] = None,
    ):
        self.mapbiomas_api_url = mapbiomas_api_url
        self._mapbiomas_token = mapbiomas_api_token or os.environ.get("MAPBIOMAS_API_TOKEN")
        self.mapbiomas_email = mapbiomas_email or os.environ.get("MAPBIOMAS_EMAIL")
        self.mapbiomas_password = mapbiomas_password or os.environ.get("MAPBIOMAS_PASSWORD")

        if not self._mapbiomas_token and not (self.mapbiomas_email and self.mapbiomas_password):
            logger.warning(
                "[MAPBIOMAS] Credenciais não localizadas. Defina MAPBIOMAS_API_TOKEN "
                "ou MAPBIOMAS_EMAIL/MAPBIOMAS_PASSWORD no ambiente (.env)."
            )

    def _get_mapbiomas_token(self) -> str:
        """
        Recupera ou gera dinamicamente um Bearer Token para a API GraphQL.

        Returns:
            str: Token de autenticação válido.
        Raises:
            RuntimeError: Caso as credenciais sejam inválidas ou a rede falhe.
        """
        if self._mapbiomas_token:
            return self._mapbiomas_token

        if not (self.mapbiomas_email and self.mapbiomas_password):
            raise RuntimeError(
                "[MAPBIOMAS] Autenticação falhou: Credenciais não configuradas."
            )

        sign_in_mutation = """
        mutation SignIn($email: String!, $password: String!) {
          signIn(email: $email, password: $password) {
            token
          }
        }
        """
        variables = {"email": self.mapbiomas_email, "password": self.mapbiomas_password}

        try:
            response = requests.post(
                self.mapbiomas_api_url,
                json={"query": sign_in_mutation, "variables": variables},
                headers={"Content-Type": "application/json"},
                timeout=30,
            )
            response.raise_for_status()
            payload = response.json()

            if "errors" in payload:
                raise RuntimeError(f"[MAPBIOMAS] Erro de SignIn: {payload['errors']}")

            token = payload["data"]["signIn"]["token"]

        except Exception as e:
            raise RuntimeError(f"[MAPBIOMAS] Erro crítico de autenticação: {e}")

        self._mapbiomas_token = token
        logger.info("[MAPBIOMAS] Token obtido com sucesso.")
        return token

    def _mapbiomas_graphql_request(self, query: str, variables: Optional[dict] = None) -> dict:
        """
        Executa requisições na API GraphQL com tolerância a falhas (Retries).
        """
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._get_mapbiomas_token()}",
        }
        
        for tentativa in range(3):
            try:
                response = requests.post(
                    self.mapbiomas_api_url,
                    json={"query": query, "variables": variables or {}},
                    headers=headers,
                    timeout=90,
                )
                response.raise_for_status()
                payload = response.json()

                if "errors" in payload:
                    raise RuntimeError(f"[MAPBIOMAS] A API retornou os seguintes erros: {payload['errors']}")

                return payload["data"]
                
            except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as e:
                logger.warning(f"[MAPBIOMAS] Tentativa {tentativa + 1}/3 falhou ({e}). Reconectando...")
                time.sleep(2)
                
        raise RuntimeError("[MAPBIOMAS] Timeout esgotado após 3 tentativas de requisição.")

    def introspect_mapbiomas_schema(self, type_name: str = "Query") -> dict:
        """Utilitário de introspecção estrutural do MapBiomas."""
        type_ref_fragment = """
        fragment TypeRef on __Type {
          name kind ofType { name kind ofType { name kind ofType { name kind ofType { name kind } } } }
        }
        """
        introspection_query = type_ref_fragment + """
        query TypeInfo($name: String!) {
          __type(name: $name) {
            name kind enumValues { name }
            fields { name args { name type { ...TypeRef } } type { ...TypeRef } }
          }
        }
        """
        return self._mapbiomas_graphql_request(introspection_query, {"name": type_name})

    def query_mapbiomas_alerts_raw(self, date_range: Tuple[str, str], limit: int = 3, page: int = 1, date_type: str = "DetectedAt") -> dict:
        """Busca o JSON bruto da coleção de alertas."""
        start_date, end_date = date_range
        graphql_query = """
        query Alerts($startDate: BaseDate, $endDate: BaseDate, $dateType: DateTypes, $limit: Int, $page: Int) {
          alerts(startDate: $startDate, endDate: $endDate, dateType: $dateType, limit: $limit, page: $page) {
            collection { alertCode areaHa bbox detectedAt crossedBiomes geometryWkt }
            metadata { totalCount }
          }
        }
        """
        variables = {"startDate": start_date, "endDate": end_date, "dateType": date_type, "limit": limit, "page": page}
        return self._mapbiomas_graphql_request(graphql_query, variables)

    def query_mapbiomas_alerts(self, date_range: Tuple[str, str], biome: str = "CERRADO", date_type: str = "DetectedAt", page_size: int = 100, max_pages: int = 50) -> List[Dict]:
        """
        Extrai iterativamente (paginação) os alertas de uma região específica.

        Args:
            date_range: Tupla com datas iniciais e finais (YYYY-MM-DD).
            biome: Filtro de bioma (Padrão: CERRADO).
            page_size: Limite de requisições por página.
            max_pages: Trava de segurança para limites de processamento.
            
        Returns:
            List[Dict]: Lista estruturada com IDs e geometrias válidas.
        """
        alerts: List[Dict] = []
        total_count = None

        for page in range(1, max_pages + 1):
            raw = self.query_mapbiomas_alerts_raw(date_range, limit=page_size, page=page, date_type=date_type)
            alerts_data = raw["alerts"]
            collection = alerts_data["collection"]

            if total_count is None:
                total_count = alerts_data.get("metadata", {}).get("totalCount")

            if not collection:
                break

            for alert in collection:
                crossed = alert.get("crossedBiomes") or []
                if biome and not any(biome.upper() in (b or "").upper() for b in crossed):
                    continue

                bbox = self._parse_bbox_string(alert.get("bbox"))
                if bbox is None:
                    continue

                alerts.append({"id": alert.get("alertCode"), "bbox": bbox, "geometry": alert.get("geometryWkt")})

            if total_count is not None and page * page_size >= total_count:
                break

        logger.info(f"[MAPBIOMAS] {len(alerts)} alertas processados do bioma {biome}.")
        return alerts

    @staticmethod
    def _parse_bbox_string(bbox_str: Optional[str]) -> Optional[List[float]]:
        """Interpretador e sanitizador de coordenadas Bounding Box."""
        if not bbox_str:
            return None
        try:
            parsed = json.loads(bbox_str)
            if isinstance(parsed, (list, tuple)) and len(parsed) == 4:
                return [float(v) for v in parsed]
        except (ValueError, TypeError):
            pass
        try:
            parts = [p.strip() for p in bbox_str.split(",")]
            if len(parts) == 4:
                return [float(p) for p in parts]
        except (ValueError, TypeError):
            pass
        return None
    
    def fetch_sentinel_item(self, bbox: List[float], date_range: Tuple[str, str]) -> Optional[Dict]:
        """
        Consulta o catálogo STAC da AWS (Earth Search) por imagens Sentinel-2 Nível 2A.
        """
        if isinstance(date_range, str):
            start_date, end_date = date_range.split('/')
        else:
            start_date, end_date = date_range
            
        stac_datetime = f"{start_date}T00:00:00Z/{end_date}T23:59:59Z"
        
        try:
            aws_url = "https://earth-search.aws.element84.com/v1/search"
            payload_aws = {
                "collections": ["sentinel-2-l2a"],
                "bbox": bbox,
                "datetime": stac_datetime,
                "limit": 1
            }
            
            resp_aws = requests.post(aws_url, json=payload_aws, timeout=15)
            resp_aws.raise_for_status()
            
            features = resp_aws.json().get("features", [])
            if features:
                return features[0]
                
            logger.warning("[STAC] Ausência de imagens disponíveis nos parâmetros fornecidos.")
        except Exception as e:
            logger.error(f"[STAC] Falha no serviço de catálogo Earth Search: {e}")

        return None

    def extract_spectral_tensor(self, stac_item: Dict, bbox: List[float]) -> Tuple[Optional[np.ndarray], Optional[Any], Optional[Any]]:
        """
        Inicia a leitura parcial (HTTP Range Requests) das bandas espectrais,
        montando um tensor multiespectral focado estritamente na coordenada solicitada.
        """
        try:
            import rasterio
            from rasterio.windows import from_bounds
            from rasterio.warp import transform_bounds
            
            assets = stac_item.get("assets", {})
            band_keys = ["blue", "green", "red", "nir"]
            
            if not all(k in assets for k in band_keys):
                logger.error("[TENSOR] Estrutura do STAC incompleta para as bandas solicitadas.")
                return None, None, None
            
            bands_data = []
            first_url = assets[band_keys[0]]["href"]
            
            with rasterio.open(first_url) as src:
                src_crs = src.crs
                bbox_utm = transform_bounds("EPSG:4326", src_crs, *bbox)
                window = from_bounds(*bbox_utm, transform=src.transform).round_offsets().round_lengths()
                window_transform = rasterio.windows.transform(window, src.transform)
                
            for bk in band_keys:
                url = assets[bk]["href"]
                with rasterio.open(url) as src:
                    band_array = src.read(1, window=window)
                    bands_data.append(band_array)
                    
            tensor = np.stack(bands_data, axis=0).astype(np.float32)
            return tensor, window_transform, src_crs
            
        except Exception as e:
            logger.error(f"[TENSOR] Exceção durante a extração das matrizes espectrais: {e}")
            return None, None, None

    def save_tensor_to_tif(self, tensor: np.ndarray, transform, crs, output_path: str):
        """Exportador de tensores Numpy para formato georreferenciado GeoTIFF."""
        import rasterio
        canais, altura, largura = tensor.shape
        
        with rasterio.open(
            output_path, 'w', driver='GTiff', height=altura, width=largura,
            count=canais, dtype=tensor.dtype, crs=crs, transform=transform,
        ) as dst:
            dst.write(tensor)

    def generate_mask_tensor(self, date_range: Tuple[str, str], transform, shape: Tuple[int, int], crs) -> Optional[np.ndarray]:
        """
        Converte as anotações poligonais vetoriais (WKT) do MapBiomas em matrizes
        numéricas contínuas (Raster), perfeitamente alinhadas com as imagens de satélite.
        """
        try:
            from shapely import wkt
            import geopandas as gpd
            from rasterio.features import rasterize
            
            alertas = self.query_mapbiomas_alerts(date_range, biome="CERRADO")
            geometrias = [wkt.loads(a["geometry"]) for a in alertas if a.get("geometry")]
            
            if not geometrias:
                return np.zeros((1, shape[0], shape[1]), dtype=np.uint8)
                
            gdf = gpd.GeoDataFrame(geometry=geometrias, crs="EPSG:4326").to_crs(crs)
            mask_2d = rasterize(
                [(geom, 1) for geom in gdf.geometry],
                out_shape=shape, transform=transform, fill=0, dtype=np.uint8
            )
            return np.expand_dims(mask_2d, axis=0)
            
        except Exception as e:
            logger.error(f"[MÁSCARA] Erro na conversão Vetor-Raster: {e}")
            return None


if __name__ == "__main__":
    """
    Interface de Linha de Comando (CLI) e Rotinas de Debugging.
    """
    set_global_seeds(42)
    pipeline = DataIngestionPipeline()

    # Opção 1: Introspecção estrutural do schema GraphQL do MapBiomas.
    # Exemplo: python data_ingestion.py --introspect Query
    if "--introspect" in sys.argv:
        idx = sys.argv.index("--introspect")
        type_name = sys.argv[idx + 1] if len(sys.argv) > idx + 1 else "Query"
        print(f"=== Introspecção do tipo '{type_name}' ===")
        info = pipeline.introspect_mapbiomas_schema(type_name)
        print(json.dumps(info, indent=2, ensure_ascii=False))
        raise SystemExit(0)

    # Opção 2: Validação bruta (raw) da resposta JSON dos alertas, sem parsing.
    # Exemplo: python data_ingestion.py --debug-alerts
    if "--debug-alerts" in sys.argv:
        print("=== Amostra bruta de alertas (sem parsing) ===")
        raw = pipeline.query_mapbiomas_alerts_raw(("2026-01-01", "2026-06-01"), limit=3)
        print(json.dumps(raw, indent=2, ensure_ascii=False))
        raise SystemExit(0)

    # Opção 3: Relatório de contagem e distribuição de alertas por Bioma.
    # Exemplo: python data_ingestion.py --list-biomes 100 10 2026-01-01 2026-06-01 DetectedAt
    if "--list-biomes" in sys.argv:
        idx = sys.argv.index("--list-biomes")
        page_size = int(sys.argv[idx + 1]) if len(sys.argv) > idx + 1 else 100
        max_pages = int(sys.argv[idx + 2]) if len(sys.argv) > idx + 2 else 10
        start_date = sys.argv[idx + 3] if len(sys.argv) > idx + 3 else "2026-01-01"
        end_date = sys.argv[idx + 4] if len(sys.argv) > idx + 4 else "2026-06-01"
        date_type = sys.argv[idx + 5] if len(sys.argv) > idx + 5 else "DetectedAt"

        biomas = {}
        total_analisados = 0
        total_count = None

        for page in range(1, max_pages + 1):
            raw = pipeline.query_mapbiomas_alerts_raw(
                (start_date, end_date), limit=page_size, page=page, date_type=date_type
            )
            alerts_data = raw["alerts"]
            collection = alerts_data["collection"]
            if total_count is None:
                total_count = alerts_data.get("metadata", {}).get("totalCount")
                print(f"[INFO] Intervalo: {start_date} a {end_date} | dateType={date_type}")
                print(f"[INFO] totalCount reportado pela API: {total_count}")

            if not collection:
                print(f"[INFO] Página {page} veio vazia, finalizando varredura.")
                break

            for alert in collection:
                for b in (alert.get("crossedBiomes") or ["(sem bioma)"]):
                    biomas[b] = biomas.get(b, 0) + 1
            total_analisados += len(collection)
            print(f"[INFO] Página {page}: {len(collection)} alertas lidos (Acumulado: {total_analisados}).")

            if total_count is not None and total_analisados >= total_count:
                break

        print(f"\n=== Relatório: {total_analisados} alertas mapeados ===")
        for nome, qtd in sorted(biomas.items(), key=lambda x: -x[1]):
            print(f"  {nome}: {qtd}")
        raise SystemExit(0)

    # Fluxo Padrão (Sem argumentos via CLI): Teste de conectividade e sanidade
    # Verifica a saúde da integração STAC (AWS) + MapBiomas (GraphQL).
    janela_validada = ("2026-01-01", "2026-06-01")
    logger.info(f"Iniciando Demonstração Padrão (Período: {janela_validada}).")

    alertas = pipeline.query_mapbiomas_alerts(janela_validada, biome="CERRADO")

    if not alertas:
        raise SystemExit("[SAÍDA] Demonstração abortada. Nenhum alerta retornado pelo MapBiomas.")

    print(f"\n[SUCESSO] {len(alertas)} alerta(s) encontrados. Testando Ingestão STAC no alerta-alvo...")
    
    alerta_alvo = alertas[0]
    print(f"  - Alvo Selecionado: ID={alerta_alvo['id']} BBOX={alerta_alvo['bbox']}")
    
    stac_item = pipeline.fetch_sentinel_item(alerta_alvo['bbox'], janela_validada)
    
    if stac_item:
        tensor, transform, crs = pipeline.extract_spectral_tensor(stac_item, alerta_alvo['bbox'])

        if tensor is not None:
            print(f"[SUCESSO] Pipeline STAC em conformidade. Tensor Final: {tensor.shape}")
            print(f"[SUCESSO] Matriz de Transformação Afim: {transform}")