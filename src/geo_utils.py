import numpy as np
import rasterio
from rasterio.features import rasterize
from typing import List, Tuple, Dict

class GeoProcessor:
    """
    Ferramentas de processamento geométrico para converter vetores em máscaras
    e preparar tiles para o treinamento de modelos de Deep Learning.
    """

    @staticmethod
    def create_mask_from_geojson(geometries: List[Dict], transform: rasterio.Affine, shape: Tuple[int, int]) -> np.ndarray:
        """
        Converte uma lista de geometrias GeoJSON em uma máscara binária (0: preservado, 1: desmatado).

        Args:
            geometries: Lista de geometrias (formato GeoJSON). Pode conter:
                - Geometrias "cruas" (shapely ou dict com 'type'/'coordinates');
                - Features no formato {'geometry': <geom>, ...} (ex: usado em run_stress_test.py);
                - Entradas vazias/inválidas (None, {}, []), que devem ser IGNORADAS
                  sem quebrar o pipeline.
            transform: Affine transform da imagem de satélite base (deve ser o
                transform do RECORTE extraído, não da cena inteira).
            shape: Tupla (altura, largura) da máscara.

        Returns:
            Máscara binária (uint8) com o shape solicitado. Se nenhuma geometria
            válida for fornecida (lista vazia ou só entradas inválidas), retorna
            uma máscara toda zerada — nunca lança exceção nesse caso, pois "sem
            desmatamento na área" é um resultado legítimo (ex: cena de reserva).

        --- Issue #2 (Bloco 2): correção aplicada ---
        Antes, a função assumia que TODO item da lista `geometries` já era uma
        geometria válida e pronta para o `rasterize`. Isso quebrava (ou gerava
        avisos silenciosos do rasterio) em dois cenários reais do projeto:
          1) Alertas sem nenhuma geometria (ex: BBOX de "reserva" ou "fazenda
             consolidada" no run_stress_test.py, onde passamos lista vazia []).
          2) Entradas malformadas vindas de fontes externas (None, {} ou [])
             que podem aparecer em respostas incompletas do MapBiomas.
        Agora a função filtra explicitamente entradas vazias/inválidas ANTES de
        chamar o rasterize, e também sabe extrair a geometria de dentro de um
        "Feature" no formato {'geometry': geom} (padrão usado no stress test),
        em vez de tentar rasterizar o dicionário inteiro por engano.
        """
        shapes = []
        for entry in geometries:
            # Ignora entradas vazias/inválidas: None, {} (dict vazio) e [] (lista vazia)
            # são todas "falsy" em Python, então um único teste cobre os 3 casos.
            if not entry:
                continue

            # Aceita tanto uma geometria "crua" quanto um Feature {'geometry': geom}.
            geom = entry.get("geometry", entry) if isinstance(entry, dict) else entry

            if not geom:
                continue

            shapes.append((geom, 1))

        # Se, depois do filtro, não sobrou nenhuma geometria válida, não há o que
        # rasterizar: retorna máscara zerada diretamente (evita passar lista vazia
        # para o rasterize e mantém o comportamento explícito e previsível).
        if not shapes:
            return np.zeros(shape, dtype=np.uint8)

        # Rasteriza os polígonos na grade da imagem
        mask = rasterize(
            shapes,
            out_shape=shape,
            transform=transform,
            fill=0,
            dtype=np.uint8
        )
        return mask

    @staticmethod
    def tile_data(scene: np.ndarray, mask: np.ndarray, tile_size: int = 256) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Divide cena (tensor) e máscara em tiles de tamanho fixo.

        Args:
            scene: Tensor espectral no formato (canais, altura, largura).
            mask: Máscara binária no formato (altura, largura), DEVE ter a
                mesma altura/largura da cena.
            tile_size: Tamanho (em pixels) de cada tile quadrado.

        Raises:
            ValueError: se a altura/largura da máscara não bater com a da
                cena. Isso é intencional: um tile mal alinhado (cena e máscara
                com shapes diferentes) corromperia o treinamento em silêncio,
                então é preferível falhar cedo e de forma explícita.

        --- Issue #2 (Bloco 2): correção aplicada ---
        Antes, a função não validava se `mask.shape` era compatível com
        `scene.shape[1:]`. Se os dois viessem de fontes diferentes (ex: um bug
        de rasterização gerando a máscara com o transform errado), o loop de
        tiling simplesmente indexava a máscara fora dos limites, podendo gerar
        tiles vazios/errados sem nenhum aviso — um erro difícil de detectar
        depois, já dentro do treinamento do modelo. Agora essa inconsistência
        de shape é barrada logo no início, com uma mensagem de erro clara.
        """
        _, h, w = scene.shape

        # Validação de consistência entre o tensor (cena) e a máscara: ambos
        # precisam descrever exatamente a mesma área/grade de pixels.
        if mask.shape != (h, w):
            raise ValueError(
                f"Shape incompatível entre cena e máscara: cena tem "
                f"altura/largura {(h, w)}, mas máscara tem shape {mask.shape}. "
                "Verifique se ambas foram geradas a partir do mesmo transform/recorte."
            )

        tiles = []

        for i in range(0, h, tile_size):
            for j in range(0, w, tile_size):
                # Extrai o tile se ele couber completamente na imagem
                if i + tile_size <= h and j + tile_size <= w:
                    s_tile = scene[:, i:i+tile_size, j:j+tile_size]
                    m_tile = mask[i:i+tile_size, j:j+tile_size]
                    tiles.append((s_tile, m_tile))
        
        return tiles

    @staticmethod
    def analyze_class_balance(mask: np.ndarray) -> Dict:
        """
        Calcula a proporção de pixels desmatados. Útil para definir pesos na Loss Function.
        """
        total = mask.size
        deforested = np.sum(mask == 1)
        return {
            "total_pixels": total,
            "deforested_pixels": deforested,
            "ratio": deforested / total if total > 0 else 0
        }