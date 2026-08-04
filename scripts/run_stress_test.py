# Realizando importações de bibliotecas essenciais para o processamento de dados geoespaciais, métricas e visualização.
import sys
import logging
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scripts.processor import DataProcessor
from scripts.metrics import MetricsEvaluator
from shapely import wkt
from shapely.geometry import mapping

# Silenciando avisos de bibliotecas externas para manter o log limpo
logging.getLogger('rasterio').setLevel(logging.WARNING)
logging.getLogger('botocore').setLevel(logging.WARNING)

# Janela temporal avaliada
TEMPORAL_WINDOW = "2026-01-01/2026-06-30"

# Coordenadas reais para as áreas de interesse
SCENARIOS = [
    {
        "id": "cenario_1_fazenda",
        "titulo": "Cenário 1: Fazenda Consolidada",
        "bbox": [-45.50, -12.20, -45.45, -12.15],
    },
    {
        "id": "cenario_2_desmatamento",
        "titulo": "Cenário 2: Desmatamento Recente",
        "bbox": [-42.9575, -5.2550, -42.8575, -5.1550],
    },
    {
        "id": "cenario_3_reserva",
        "titulo": "Cenário 3: Reserva Natural na Seca",
        "bbox": [-46.8603, -10.9095, -46.7603, -10.8095],
    }
]

def _bboxes_intersect(b1, b2):
    """Verifica se dois bounding boxes [min_lon, min_lat, max_lon, max_lat] se interceptam espacialmente."""
    return not (b1[2] < b2[0] or b1[0] > b2[2] or b1[3] < b2[1] or b1[1] > b2[3])

def fetch_real_ground_truth(processor, scenario_bbox, temporal_window):
    """
    Consulta a API do MapBiomas e extrai apenas os alertas que ocorrem dentro ou
    sobrepostos à BBOX do cenário atual, retornando os polígonos para rasterização.
    """
    start_date, end_date = temporal_window.split('/')
    
    # Resgata os alertas reais daquele período
    alerts = processor.ingestor.query_mapbiomas_alerts((start_date, end_date), biome="CERRADO")
    
    geojson_features = []
    for alert in alerts:
        a_bbox = alert.get("bbox")
        
        # Se houver interseção entre a área do cenário e o BBOX do alerta
        if a_bbox and _bboxes_intersect(scenario_bbox, a_bbox):
            
            # Pega o texto WKT que guardamos no data_ingestion.py
            wkt_text = alert.get("geometry")
            
            if wkt_text:
                # 1. Transforma o texto WKT em um objeto geométrico
                poligono_shapely = wkt.loads(wkt_text)
                
                # 2. Converte o objeto geométrico para o formato de dicionário GeoJSON
                geometria_geojson = mapping(poligono_shapely)
                
                # 3. Empacota tudo como uma "Feature" válida e adiciona à lista
                geojson_features.append({
                    "type": "Feature",
                    "geometry": geometria_geojson,
                    "properties": {"id": alert.get("id")}
                })
            
    return geojson_features

def prepare_rgb_for_plot(tensor):
    """Converte o tensor Sentinel-2 (B, G, R) para visualização RGB."""
    rgb = np.dstack((tensor[2], tensor[1], tensor[0]))
    p2, p98 = np.percentile(rgb, (2, 98))
    rgb_norm = np.clip((rgb - p2) / (p98 - p2 + 1e-8), 0, 1)
    return rgb_norm

def plot_scenario_results(rgb_img, ndvi_map, pred_mask, target_mask, title, metrics):
    """Plota a matriz comparativa de 4 gráficos estruturada para análise visual."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(f"[PIPELINE] Processando: {title} | IoU: {metrics['iou']:.1f}% | Acurácia: {metrics['acc']:.1f}%", fontsize=14, fontweight='bold')
    
    # 1. Satélite Real
    axes[0].imshow(rgb_img)
    axes[0].set_title("1. Visão Satélite (Sentinel-2)", fontsize=10)
    axes[0].axis("off")
    
    # 2. Álgebra de Mapas (NDVI)
    axes[1].imshow(ndvi_map, cmap='RdYlGn', vmin=-0.2, vmax=0.8)
    axes[1].set_title("2. Processamento NDVI", fontsize=10)
    axes[1].axis("off")
    
    # 3. Predição do Baseline (Limiar)
    cmap_pred = ListedColormap(['#FFF0F0', '#7C0A02']) 
    axes[2].imshow(pred_mask, cmap=cmap_pred, vmin=0, vmax=1)
    axes[2].set_title("3. Alerta do Baseline", fontsize=10)
    axes[2].axis("off")
    
    # 4. Gabarito Rasterizado Real (MapBiomas)
    axes[3].imshow(target_mask, cmap='gray', vmin=0, vmax=1)
    axes[3].set_title("4. Gabarito Rasterizado (MapBiomas)", fontsize=10)
    axes[3].axis("off")
    
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.show()

def run_visual_stress_test():
    """Orquestrador principal para os testes visuais de estresse."""
    print("\n" + "="*70)
    print(" INICIANDO TESTE DE ESTRESSE DO PIPELINE ECOGUARD-CERRADO")
    print("="*70)

    processor = DataProcessor()
    
    for c in SCENARIOS:
        print(f"\n[{c['titulo'].upper()}]")
        print(f" -> Passo 1: Analisando área e extraindo alertas MapBiomas...")
        
        try:
            # Captura a verdade terrestre *diretamente* da API para este exato momento e local
            real_geojson_features = fetch_real_ground_truth(processor, c['bbox'], TEMPORAL_WINDOW)
            print(f"    [+] {len(real_geojson_features)} alerta(s) oficial(is) encontrado(s) nesta região.")

            print(f" -> Passo 2: Baixando imagens Sentinel-2 (AWS) e gerando tensores...")

            # Pipeline extrai o tensor AWS e alinha o gabarito com a exata BBOX capturada
            tiles, img_transform = processor.run_full_pipeline(
                bbox=c['bbox'], 
                datetime_range=TEMPORAL_WINDOW, 
                geojson_features=real_geojson_features
            )
            
            if not tiles:
                print("    [!] Falha ao extrair dados STAC para este BBOX. Pulando.")
                continue
                
            print(f" -> Passo 3: Localizando quadrante ideal para amostragem...")
            
            # 1. Definimos o primeiro tile como padrão (o que enquadrou melhor visualmente)
            best_tile = tiles[0]
            best_idx = 0
            max_deforestation_pixels = 0
            
            # 2. Varremos os tiles buscando onde está o desmatamento real do gabarito (MapBiomas)
            for idx, (s_t, m_t) in enumerate(tiles):
                pixels_desmatados = m_t.sum()
                
                if pixels_desmatados > max_deforestation_pixels:
                    max_deforestation_pixels = pixels_desmatados
                    best_tile = (s_t, m_t)
                    best_idx = idx
            
            # Atualiza as variáveis para uso no restante do pipeline
            s_tile, m_tile = best_tile
            
            if max_deforestation_pixels == 0:
                print("    [!] Gabarito vazio (ausência de desmatamento). Focando na paisagem principal (tile 0).")
            else:
                print(f"    [+] Desmatamento localizado no tile {best_idx} ({max_deforestation_pixels} pixels ativados).")

            print(f" -> Passo 4: Processando NDVI e calculando métricas contra o baseline...")
            
            # Processa o baseline real (cálculo sobre o tensor real recém-baixado)
            ndvi_tensor = MetricsEvaluator.calculate_ndvi(s_tile)
            pred_mask = (ndvi_tensor < 0.25).astype(np.uint8)
            
            # Audita o modelo comparando sua previsão com a rasterização do MapBiomas
            acc = MetricsEvaluator.calculate_accuracy(pred_mask, m_tile) * 100
            iou = MetricsEvaluator.calculate_iou(pred_mask, m_tile) * 100
            metrics = {"acc": acc, "iou": iou}
            
            # Exibe os resultados analíticos e plota a prancha visual para interpretação humana
            print(f" -> [RESULTADO] Acurácia Global: {acc:.1f}% | IoU: {iou:.1f}%")
            print(f" -> Renderizando prancha visual comparativa...\n")

            plot_scenario_results(prepare_rgb_for_plot(s_tile), ndvi_tensor, pred_mask, m_tile, c['titulo'], metrics)
            
        except Exception as e:
            print(f" -> [ERRO CRÍTICO] Falha na execução deste cenário: {str(e)}")

if __name__ == "__main__":
    run_visual_stress_test()