import os
import random
import logging
import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

# Carrega variáveis de um arquivo .env local, se existir e se python-dotenv
# estiver instalado. Isso permite manter tokens/credenciais fora do código
# e fora do histórico do terminal.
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

                alerts.append({"id": alert.get("alertCode"), "bbox": bbox})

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
        Tenta buscar a imagem via Brazil Data Cube. Se falhar ou não houver token,
        realiza o Fallback acessando a API STAC pública da AWS (Earth Search).
        """
        start_date, end_date = date_range.split('/')
        stac_datetime = f"{start_date}T00:00:00Z/{end_date}T23:59:59Z"
        bdc_token = os.environ.get("BDC_ACCESS_TOKEN")

        # Configuração de ordenação STAC para priorizar o menor percentual de nuvens
        stac_sortby = [{"field": "eo:cloud_cover", "direction": "asc"}]

        # 1. Tentativa Primária: Brazil Data Cube (BDC)
        if bdc_token:
            try:
                logger.info("[STAC] Acessando Brazil Data Cube via STAC...")
                bdc_url = "https://data.inpe.br/stac/search"
                headers = {"Authorization": f"Bearer {bdc_token}"}
                payload = {
                    "collections": ["S2-16D-2"], # Coleção genérica do BDC. Ajuste se necessário.
                    "bbox": bbox,
                    "datetime": stac_datetime,
                    "limit": 1,
                    "sortby": stac_sortby
                }
                resp = requests.post(bdc_url, json=payload, headers=headers, timeout=15)
                resp.raise_for_status()
                
                features = resp.json().get("features", [])
                if features:
                    logger.info("[STAC] Imagem resgatada com sucesso via BDC!")
                    return features[0]
            except Exception as e:
                logger.warning(f"[STAC] Falha ao consultar BDC: {e}. Iniciando Fallback AWS...")
        else:
            logger.info("[STAC] Sem BDC_ACCESS_TOKEN. Acionando Fallback (AWS Earth Search)...")

        # 2. Fallback: AWS Earth Search
        try:
            aws_url = "https://earth-search.aws.element84.com/v1/search"
            payload_aws = {
                "collections": ["sentinel-2-l2a"],
                "bbox": bbox,
                "datetime": stac_datetime,
                "limit": 1,
                "sortby": stac_sortby
            }
            resp_aws = requests.post(aws_url, json=payload_aws, timeout=15)
            resp_aws.raise_for_status()
            
            features_aws = resp_aws.json().get("features", [])
            if features_aws:
                logger.info("[STAC] Imagem Sentinel-2 resgatada via AWS Element 84!")
                return features_aws[0]
                
            logger.warning("[STAC] Nenhuma imagem encontrada no Fallback AWS para os parâmetros fornecidos.")
        except Exception as e:
            logger.error(f"[STAC] Falha crítica no Fallback AWS: {e}")

        return None

    def extract_spectral_tensor(self, stac_item: Dict, bbox: List[float]) -> Tuple[Optional[np.ndarray], Optional[Any]]:
        """
        Constrói o tensor (4, H, W) com as bandas espectrais extraídas do STAC item,
        recortando exatamente a área da Bounding Box (bbox).
        """
        try:
            import rasterio
            from rasterio.windows import from_bounds
            from rasterio.warp import transform_bounds
            
            assets = stac_item.get("assets", {})
            
            # Diferencia o mapeamento de bandas: AWS (Earth Search) usa nomes, BDC usa 'B02'
            if "blue" in assets:
                band_keys = ["blue", "green", "red", "nir"]
            elif "B02" in assets:
                band_keys = ["B02", "B03", "B04", "B08"]
            else:
                logger.error("[TENSOR] Não foi possível identificar as bandas no STAC item.")
                return None
            
            bands_data = []
            
            # 1. Abre a primeira banda para ler metadados espaciais e calcular a janela
            first_url = assets[band_keys[0]]["href"]
            
            with rasterio.open(first_url) as src:
                src_crs = src.crs
                
                # 2. Reprojeta o BBOX de WGS84 (MapBiomas) para o CRS nativo do Sentinel-2 (UTM)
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
                    # Lê apenas o recorte necessário via HTTP Range Requests
                    band_array = src.read(1, window=window)
                    bands_data.append(band_array)
                    
            # 7. Empilha as 4 bandas no formato (4, H, W)
            tensor = np.stack(bands_data, axis=0).astype(np.float32)
            logger.info(f"[TENSOR] Tensor extraído com sucesso. Shape final: {tensor.shape}")

            # 8. Retorna o tensor e o transform para uso posterior (georreferenciamento)
            return tensor, window_transform
            
        except ImportError:
            logger.error("[TENSOR] 'rasterio' não instalado. Instale com 'pip install rasterio'.")
            return None, None
        except Exception as e:
            logger.error(f"[TENSOR] Erro ao extrair tensor: {e}")
            return None, None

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

    # 4. Fluxo principal (Default): Demonstração STAC + MapBiomas
    janela_validada = ("2026-01-01", "2026-06-01")
    logger.info(f"Iniciando captura de dados no período: {janela_validada}")

    alertas = pipeline.query_mapbiomas_alerts(janela_validada, biome="CERRADO")

    if not alertas:
        raise SystemExit("[SAÍDA] Nenhum alerta retornado pela API do MapBiomas para o período.")

    print(f"\n[SUCESSO] {len(alertas)} alerta(s) encontrados. Testando fallback STAC no primeiro alerta...")
    
    alerta_alvo = alertas[0]
    print(f"  - Alvo: ID={alerta_alvo['id']} BBOX={alerta_alvo['bbox']}")
    
    stac_item = pipeline.fetch_sentinel_item(alerta_alvo['bbox'], janela_validada)
    
    if stac_item:
        # Desempacota o retorno da função extract_spectral_tensor
        tensor, transform = pipeline.extract_spectral_tensor(stac_item, alerta_alvo['bbox'])

        if tensor is not None:
            print(f"[SUCESSO] Pipeline STAC concluído. Formato do Tensor: {tensor.shape}")
            print(f"[SUCESSO] Transform do recorte: {transform}")