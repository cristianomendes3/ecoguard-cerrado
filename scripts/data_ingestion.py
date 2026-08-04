import os
import random
import logging
import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

import warnings
import logging

# Silencia o rasterio para mensagens de INFO
logging.getLogger("rasterio").setLevel(logging.ERROR)
logging.getLogger("botocore").setLevel(logging.ERROR)

# Ignora avisos de funções obsoletas (DeprecationWarning do NumPy 2.5)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Carrega variáveis de ambiente do arquivo .env local, mantendo credenciais seguras.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def set_global_seeds(seed: int = 42) -> None:
    """
    Trava a aleatoriedade de todas as bibliotecas usadas no pipeline.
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
        logger.info(f"[SEED] random, numpy e torch travados com seed={seed}.")
    except ImportError:
        logger.info(f"[SEED] random e numpy travados com seed={seed} (torch não instalado).")


class DataIngestionPipeline:
    """
    Cliente para a API v2 do MapBiomas Alerta (GraphQL): cuida da
    autenticação (Bearer Token) e da consulta de alertas de
    desmatamento.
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
                "[MAPBIOMAS] Nenhuma credencial encontrada. Defina "
                "MAPBIOMAS_API_TOKEN, ou MAPBIOMAS_EMAIL + MAPBIOMAS_PASSWORD "
                "no .env para login automático via mutation signIn."
            )

    # ------------------------------------------------------------------
    # Autenticação MapBiomas
    # ------------------------------------------------------------------
    def _get_mapbiomas_token(self) -> str:
        """
        Garante um Bearer Token válido. Usa o token fixo se houver;
        senão, faz login automático via mutation `signIn` e cacheia o
        resultado na instância.
        """
        if self._mapbiomas_token:
            return self._mapbiomas_token

        if not (self.mapbiomas_email and self.mapbiomas_password):
            raise RuntimeError(
                "[MAPBIOMAS] Sem token e sem email/senha configurados. Defina "
                "MAPBIOMAS_API_TOKEN ou MAPBIOMAS_EMAIL + MAPBIOMAS_PASSWORD."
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
                raise RuntimeError(f"[MAPBIOMAS] Falha no login (signIn): {payload['errors']}")

            token = payload["data"]["signIn"]["token"]

        except requests.RequestException as e:
            raise RuntimeError(f"[MAPBIOMAS] Erro de rede ao tentar logar (signIn): {e}")
        except (KeyError, TypeError) as e:
            raise RuntimeError(f"[MAPBIOMAS] Resposta inesperada do signIn: {e}")

        self._mapbiomas_token = token
        logger.info("[MAPBIOMAS] Login automático (signIn) bem-sucedido, token obtido.")
        return token

    def _mapbiomas_graphql_request(self, query: str, variables: Optional[dict] = None) -> dict:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._get_mapbiomas_token()}",
        }
        response = requests.post(
            self.mapbiomas_api_url,
            json={"query": query, "variables": variables or {}},
            headers=headers,
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()

        if "errors" in payload:
            raise RuntimeError(f"[MAPBIOMAS] API retornou erros: {payload['errors']}")

        return payload["data"]

    # ------------------------------------------------------------------
    # Introspecção (debug/manutenção do schema)
    # ------------------------------------------------------------------
    def introspect_mapbiomas_schema(self, type_name: str = "Query") -> dict:
        """
        Faz introspecção de um tipo do schema GraphQL do MapBiomas.
        Use se a query `alerts` voltar a quebrar no futuro:

            pipeline.introspect_mapbiomas_schema("Query")
            pipeline.introspect_mapbiomas_schema("AlertDataCollection")
            pipeline.introspect_mapbiomas_schema("AlertData")
        """
        type_ref_fragment = """
        fragment TypeRef on __Type {
          name
          kind
          ofType {
            name
            kind
            ofType {
              name
              kind
              ofType {
                name
                kind
                ofType {
                  name
                  kind
                }
              }
            }
          }
        }
        """
        introspection_query = (
            type_ref_fragment
            + """
        query TypeInfo($name: String!) {
          __type(name: $name) {
            name
            kind
            enumValues {
              name
            }
            fields {
              name
              args {
                name
                type { ...TypeRef }
              }
              type { ...TypeRef }
            }
          }
        }
        """
        )
        return self._mapbiomas_graphql_request(introspection_query, {"name": type_name})

    # ------------------------------------------------------------------
    # Consulta MapBiomas
    # ------------------------------------------------------------------
    def query_mapbiomas_alerts_raw(
        self,
        date_range: Tuple[str, str],
        limit: int = 3,
        page: int = 1,
        date_type: str = "DetectedAt",
    ) -> dict:
        """
        Busca alertas SEM nenhum processamento, retornando o JSON bruto
        da API (incluindo `metadata`, que traz o total de registros para
        paginação). Útil para inspecionar o formato exato de campos como
        `bbox` (string) antes de confiar no parser definitivo.
        """
        start_date, end_date = date_range
        graphql_query = """
        query Alerts($startDate: BaseDate, $endDate: BaseDate, $dateType: DateTypes, $limit: Int, $page: Int) {
          alerts(startDate: $startDate, endDate: $endDate, dateType: $dateType, limit: $limit, page: $page) {
            collection {
              alertCode
              areaHa
              bbox
              detectedAt
              crossedBiomes
              geometryWkt
            }
            metadata {
              totalCount
            }
          }
        }
        """
        variables = {
            "startDate": start_date,
            "endDate": end_date,
            "dateType": date_type,
            "limit": limit,
            "page": page,
        }
        return self._mapbiomas_graphql_request(graphql_query, variables)

    def query_mapbiomas_alerts(
        self,
        date_range: Tuple[str, str],
        biome: str = "CERRADO",
        date_type: str = "DetectedAt",
        page_size: int = 100,
        max_pages: int = 50,
    ) -> List[Dict]:
        """
        Consulta alertas de desmatamento reais na API v2 do MapBiomas e
        retorna uma lista de dicts com `id` (alertCode) e `bbox`
        (lista [min_lon, min_lat, max_lon, max_lat]), filtrados por bioma —
        contrato esperado pelo restante do pipeline (Issue 2).

        A API não tem um argumento direto para filtrar por bioma na
        query `alerts` (exigiria `territoryCategory` + IDs internos de
        território). Por isso o filtro por bioma é feito no Python,
        usando o campo `crossedBiomes` de cada alerta — e para isso
        percorremos TODAS as páginas do período (via `metadata.totalCount`),
        já que biomas com poucos alertas podem estar em qualquer parte
        da lista.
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
                    logger.warning(
                        f"[MAPBIOMAS] Alerta {alert.get('alertCode')} sem bbox válido, ignorado."
                    )
                    continue

                alerts.append({"id": alert.get("alertCode"), "bbox": bbox, "geometry": alert.get("geometryWkt")})

            if total_count is not None and page * page_size >= total_count:
                break

        logger.info(
            f"[MAPBIOMAS] {len(alerts)} alertas de '{biome}' recuperados para o "
            f"intervalo {date_range} (de um total de {total_count} alertas no período)."
        )
        return alerts

    @staticmethod
    def _parse_bbox_string(bbox_str: Optional[str]) -> Optional[List[float]]:
        """
        Converte o campo `bbox` (String) da API do MapBiomas para
        [min_lon, min_lat, max_lon, max_lat]. Suporta os formatos mais
        prováveis (CSV "a,b,c,d" ou JSON "[a,b,c,d]"). Se a amostra real
        via `query_mapbiomas_alerts_raw` mostrar outro formato, ajuste aqui.
        """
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

        logger.warning(f"[MAPBIOMAS] Não foi possível interpretar o formato de bbox: {bbox_str!r}")
        return None
    
    # ------------------------------------------------------------------
    # Consulta STAC (Sentinel-2)
    # ------------------------------------------------------------------
    def fetch_sentinel_item(self, bbox: List[float], date_range: Tuple[str, str]) -> Optional[Dict]:
        """
        Busca a imagem de satélite diretamente na API STAC pública 
        da AWS (Earth Search), retornando o dicionário nativo.
        """
        if isinstance(date_range, str):
            start_date, end_date = date_range.split('/')
        else:
            start_date, end_date = date_range
            
        # Formata para o padrão RFC3339 exigido pela AWS
        stac_datetime = f"{start_date}T00:00:00Z/{end_date}T23:59:59Z"
        
        logger.info("[STAC] Acessando AWS Earth Search...")
        
        try:
            aws_url = "https://earth-search.aws.element84.com/v1/search"
            
            # Payload minimalista garantindo estabilidade
            payload_aws = {
                "collections": ["sentinel-2-l2a"],
                "bbox": bbox,
                "datetime": stac_datetime,
                "limit": 1
            }
            
            resp_aws = requests.post(aws_url, json=payload_aws, timeout=15)
            
            if resp_aws.status_code != 200:
                logger.error(f"[STAC] Erro detalhado da AWS: {resp_aws.text}")
                
            resp_aws.raise_for_status()
            
            features = resp_aws.json().get("features", [])
            if features:
                logger.info("[STAC] Imagem Sentinel-2 resgatada com sucesso via AWS!")
                # Retorna o dicionário real e limpo da imagem STAC
                return features[0]
                
            logger.warning("[STAC] Nenhuma imagem encontrada na AWS para os parâmetros.")
        except Exception as e:
            logger.error(f"[STAC] Falha na comunicação com a AWS: {e}")

        return None

    def extract_spectral_tensor(self, stac_item: Dict, bbox: List[float]) -> Tuple[Optional[np.ndarray], Optional[Any], Optional[Any]]:
        """
        Constrói o tensor (4, H, W) com as bandas espectrais extraídas da AWS,
        recortando exatamente a área da Bounding Box (bbox).
        """
        try:
            import rasterio
            from rasterio.windows import from_bounds
            from rasterio.warp import transform_bounds
            
            # O objeto stac_item agora é um dicionário real
            assets = stac_item.get("assets", {})
            
            # Mapeamento definitivo de bandas para a AWS Earth Search
            band_keys = ["blue", "green", "red", "nir"]
            
            if not all(k in assets for k in band_keys):
                logger.error("[TENSOR] Bandas espectrais necessárias não encontradas no STAC item.")
                return None, None
            
            bands_data = []
            
            # 1. Abre a primeira banda para ler metadados espaciais e calcular a janela
            first_url = assets[band_keys[0]]["href"]
            
            with rasterio.open(first_url) as src:
                src_crs = src.crs
                
                # 2. Reprojeta o BBOX para o CRS nativo do Sentinel-2 (UTM)
                bbox_utm = transform_bounds("EPSG:4326", src_crs, *bbox)
                
                # 3. Calcula a janela (pixels) correspondente ao BBOX
                window = from_bounds(*bbox_utm, transform=src.transform)

                # 4. Arredonda para evitar erro de shape entre bandas
                window = window.round_offsets().round_lengths()

                # 5. Salva o transform específico deste recorte
                window_transform = rasterio.windows.transform(window, src.transform)
                
            # 6. Baixa os pixels de cada banda apenas dentro dessa janela
            for bk in band_keys:
                url = assets[bk]["href"]
                with rasterio.open(url) as src:
                    # Leitura em memória via HTTP Range Requests (Tiling espacial)
                    band_array = src.read(1, window=window)
                    bands_data.append(band_array)
                    
            # 7. Empilha as 4 bandas no formato (4, H, W)
            tensor = np.stack(bands_data, axis=0).astype(np.float32)
            logger.info(f"[TENSOR] Tensor extraído com sucesso. Shape final: {tensor.shape}")

            return tensor, window_transform, src_crs
            
        except ImportError:
            logger.error("[TENSOR] 'rasterio' não instalado.")
            return None, None, None
        except Exception as e:
            logger.error(f"[TENSOR] Erro ao extrair tensor: {e}")
            return None, None, None

    def save_tensor_to_tif(self, tensor: np.ndarray, transform, crs, output_path: str):
        """
        Salva um tensor multiespectral no formato GeoTIFF.
        """
        import rasterio
        
        # O tensor está no formato (Canais, Altura, Largura)
        canais, altura, largura = tensor.shape
        
        with rasterio.open(
            output_path,
            'w',
            driver='GTiff',
            height=altura,
            width=largura,
            count=canais,
            dtype=tensor.dtype,
            crs=crs,
            transform=transform,
        ) as dst:
            dst.write(tensor)
        logger.info(f"[ARQUIVO] Salvo com sucesso em: {output_path}")

    def generate_mask_tensor(self, date_range: Tuple[str, str], transform, shape: Tuple[int, int], crs) -> Optional[np.ndarray]:
        """
        Consulta os alertas do MapBiomas, extrai os polígonos (WKT) 
        e os rasteriza em uma máscara binária compatível com a imagem de satélite.
        """
        try:
            from shapely import wkt
            import geopandas as gpd
            from rasterio.features import rasterize
            
            logger.info("[MÁSCARA] Buscando polígonos no MapBiomas para rasterização...")
            # Busca os alertas (isso traz os dados em WKT)
            alertas = self.query_mapbiomas_alerts(date_range, biome="CERRADO")
            
            geometrias = []
            for alerta in alertas:
                if alerta.get("geometry"):
                    geom = wkt.loads(alerta["geometry"])
                    geometrias.append(geom)
            
            # Se não houver alertas na data, a máscara é toda preta (zeros)
            if not geometrias:
                logger.info("[MÁSCARA] Nenhum alerta encontrado. Gerando máscara vazia.")
                return np.zeros((1, shape[0], shape[1]), dtype=np.uint8)
                
            # Cria um GeoDataFrame e reprojeta para o mesmo CRS (UTM) da imagem do Sentinel-2
            gdf = gpd.GeoDataFrame(geometry=geometrias, crs="EPSG:4326")
            gdf = gdf.to_crs(crs)
            
            # Desenha (rasteriza) os polígonos na matriz!
            mask_2d = rasterize(
                [(geom, 1) for geom in gdf.geometry],
                out_shape=shape,       # Usa a exata mesma (Altura, Largura) do tensor da imagem
                transform=transform,   # Usa a exata mesma posição geográfica da imagem
                fill=0,
                dtype=np.uint8
            )
            
            # Adiciona a dimensão do canal para ficar (1, H, W)
            mask_tensor = np.expand_dims(mask_2d, axis=0)
            logger.info(f"[MÁSCARA] Máscara gerada com sucesso. Shape: {mask_tensor.shape}")
            return mask_tensor
            
        except ImportError as e:
            logger.error(f"[MÁSCARA] Instale as bibliotecas geoespaciais: pip install geopandas shapely. Erro: {e}")
            return None
        except Exception as e:
            logger.error(f"[MÁSCARA] Erro ao gerar máscara: {e}")
            return None

if __name__ == "__main__":
    import sys
    set_global_seeds(42)
    pipeline = DataIngestionPipeline()

    # 1. Uso: python data_ingestion.py --introspect [NomeDoTipo]
    if "--introspect" in sys.argv:
        idx = sys.argv.index("--introspect")
        type_name = sys.argv[idx + 1] if len(sys.argv) > idx + 1 else "Query"
        print(f"=== Introspecção do tipo '{type_name}' ===")
        info = pipeline.introspect_mapbiomas_schema(type_name)
        print(json.dumps(info, indent=2, ensure_ascii=False))
        raise SystemExit(0)

    # 2. Uso: python data_ingestion.py --debug-alerts
    if "--debug-alerts" in sys.argv:
        print("=== Amostra bruta de alertas (sem parsing) ===")
        raw = pipeline.query_mapbiomas_alerts_raw(("2026-01-01", "2026-06-01"), limit=3)
        print(json.dumps(raw, indent=2, ensure_ascii=False))
        raise SystemExit(0)

    # 3. Uso: python data_ingestion.py --list-biomes [page_size] [max_pages] [start_date] [end_date] [dateType]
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
                print(f"[INFO] Página {page} veio vazia, parando a paginação.")
                break

            for alert in collection:
                for b in (alert.get("crossedBiomes") or ["(sem bioma)"]):
                    biomas[b] = biomas.get(b, 0) + 1
            total_analisados += len(collection)
            print(f"[INFO] Página {page}: {len(collection)} alertas (acumulado: {total_analisados})")

            if total_count is not None and total_analisados >= total_count:
                break

        print(f"\n=== {total_analisados} alertas analisados no total ===")
        for nome, qtd in sorted(biomas.items(), key=lambda x: -x[1]):
            print(f"  {nome}: {qtd}")
        raise SystemExit(0)

    # 4. Uso: python data_ingestion.py --download-cenariosunet
    if "--download-cenariosunet" in sys.argv:
        print("=== Iniciando Download dos Cenários para U-Net ===")
        
        os.makedirs("dados/cenarios_unet/imagens", exist_ok=True)
        os.makedirs("dados/cenarios_unet/mascaras", exist_ok=True)
        
        cenarios_unet = [
            {
                "id": "cenario_1_fazenda",
                "titulo": "Cenário 1: Fazenda Consolidada",
                "bbox": [-45.50, -12.20, -45.45, -12.15],
                "data": ("2026-01-01", "2026-06-30")
            },
            {
                "id": "cenario_2_desmatamento",
                "titulo": "Cenário 2: Desmatamento Recente",
                "bbox": [-42.9575, -5.2550, -42.8575, -5.1550],
                "data": ("2026-01-01", "2026-06-30")
            },
            {
                "id": "cenario_3_reserva",
                "titulo": "Cenário 3: Reserva Natural na Seca",
                "bbox": [-46.8603, -10.9095, -46.7603, -10.8095],
                "data": ("2026-01-01", "2026-06-30")
            },
        ]
        
        for cenario in cenarios_unet:
            print(f"\n-> Processando {cenario['id']}...")
            
            # 4.1 Busca a IMAGEM no STAC
            stac_item = pipeline.fetch_sentinel_item(cenario["bbox"], cenario["data"])
            
            if stac_item:
                tensor, transform, crs = pipeline.extract_spectral_tensor(stac_item, cenario["bbox"])
                
                if tensor is not None:
                    caminho_img = f"dados/cenarios_unet/imagens/{cenario['id']}.tif"
                    pipeline.save_tensor_to_tif(tensor, transform, crs, caminho_img)
                    
                    # 4.2 Gera a MÁSCARA baseada no MapBiomas
                    altura, largura = tensor.shape[1], tensor.shape[2]
                    
                    mascara_tensor = pipeline.generate_mask_tensor(
                        date_range=cenario["data"],
                        transform=transform,
                        shape=(altura, largura),
                        crs=crs
                    )
                    
                    if mascara_tensor is not None:
                        caminho_mask = f"dados/cenarios_unet/mascaras/{cenario['id']}.tif"
                        pipeline.save_tensor_to_tif(mascara_tensor, transform, crs, caminho_mask)
                        print(f"[SUCESSO] Par (Imagem + Máscara) gerado para {cenario['id']}!")
            else:
                print(f"[ERRO] Não foi possível encontrar imagem para {cenario['id']}")
                
        raise SystemExit(0)

    # 5. Fluxo principal (Default): Demonstração STAC + MapBiomas
    janela_validada = ("2026-01-01", "2026-06-01")
    logger.info(f"Iniciando captura de dados no período: {janela_validada}")

    alertas = pipeline.query_mapbiomas_alerts(janela_validada, biome="CERRADO")

    if not alertas:
        raise SystemExit("[SAÍDA] Nenhum alerta retornado pela API do MapBiomas para o período.")

    print(f"\n[SUCESSO] {len(alertas)} alerta(s) encontrados. Testando ingestão STAC via AWS no primeiro alerta...")
    
    alerta_alvo = alertas[0]
    print(f"  - Alvo: ID={alerta_alvo['id']} BBOX={alerta_alvo['bbox']}")
    
    stac_item = pipeline.fetch_sentinel_item(alerta_alvo['bbox'], janela_validada)
    
    if stac_item:
        # Desempacota o retorno da função extract_spectral_tensor
        tensor, transform, crs = pipeline.extract_spectral_tensor(stac_item, alerta_alvo['bbox'])

        if tensor is not None:
            print(f"[SUCESSO] Pipeline STAC concluído. Formato do Tensor: {tensor.shape}")
            print(f"[SUCESSO] Transform do recorte: {transform}")