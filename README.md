```markdown
# 🌳 EcoGuard-Cerrado: Segmentação Espaço-Temporal de Desmatamento para Auditoria ESG

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)](https://pytorch.org/)
[![Status](https://img.shields.io/badge/Status-Fase%202%20(E2)%3A%20Concluído-success.svg)]()

> **Projeto de Inteligência Artificial Aplicada (TIC 44 - CTE-IA)**  
> **Objetivo:** Automatizar a detecção de desmatamento recente no bioma Cerrado (Matopiba) em conformidade com a Lei Europeia Antidesmatamento (EUDR), superando o "Paradoxo da Acurácia" e as limitações sazonais dos índices vegetativos tradicionais através de Visão Computacional.

---

## 📌 O Desafio e a Inovação (Arquitetura RGB-T)

Métodos tradicionais de monitoramento baseados em índices (como o NDVI) perdem a precisão durante a estação seca do Cerrado. A perda natural de folhagem confunde os algoritmos estáticos, gerando falsos positivos massivos em áreas de reserva ambiental ou fazendas na entressafra.

O **EcoGuard-Cerrado** resolve este problema abandonando abordagens baseadas exclusivamente em pixels e adotando uma **Arquitetura de Visão Aumentada**. Desenvolvemos uma rede **U-Net (ResNet34)** que consome matrizes multiespectrais de **4 canais (RGB-T)**:
*   **Visão Espacial (RGB):** As bandas ópticas do ano atual são submetidas a um estiramento de contraste, permitindo à rede identificar a textura física de solos expostos e as geometrias retilíneas criadas por maquinário pesado.
*   **Lanterna Temporal (Canal T):** Injetamos o *Delta NDVI* (a queda na clorofila entre o ano anterior e o atual) padronizado via **Z-Score**. Isso ensina à rede a "física" do terreno sem saturar os pesos da convolução inicial.

O resultado é um modelo imune à sazonalidade, alcançando um **IoU de 51.30%** e capaz de refutar alertas oficiais (falsos positivos) do próprio banco de dados governamental.

---

## ⚙️ Pipeline Cloud-Native

Este projeto não depende de downloads manuais em massa. O ecossistema processa os dados de forma fluida a partir da nuvem:
1. **Ingestão Dinâmica:** Interação direta com a API GraphQL do MapBiomas Alerta e consumo de imagens Cloud Optimized GeoTIFF (COG) da coleção Sentinel-2 via API STAC (AWS Earth Search).
2. **Engenharia de Dados em Memória:** Rasterização geodésica de polígonos, Tiling espacial dinâmico (recortes de 256x256), balanceamento posicional e Data Augmentation estocástico.
3. **Deep Learning:** Acumulação de Gradientes (*Gradient Accumulation*) para viabilizar inferência de alta resolução e mitigação de classes desbalanceadas via função *BCEDiceLoss*.

---

## 📂 Estrutura do Repositório

O repositório foi rigorosamente modularizado seguindo padrões de engenharia de software[cite: 26], isolando ingestão, pré-processamento, modelagem e testes:

```text
ecoguard-cerrado/
├── scripts/                          # Núcleo analítico e de orquestração
│   ├── data_ingestion.py             # Interfaces API (GraphQL/STAC AWS)
│   ├── geo_processor.py              # Rasterização e Tiling
│   ├── processor.py                  # Orquestrador central de ingestão e geometria
│   ├── metrics.py                    # Operações de álgebra e métricas de IoU/Acurácia
│   ├── dataset.py                    # PyTorch Dataset (Contraste RGB + Z-Score)
│   ├── model.py                      # U-Net SMP (4 Canais) e BCEDiceLoss
│   ├── train.py                      # Loop de treinamento com MLflow
│   ├── generate_tiles.py             # Script construtor da base espaço-temporal
│   ├── evaluate_baseline_stress.py   # Auditoria da falha algorítmica do NDVI
│   ├── evaluate_unet_stress.py       # Auditoria do modelo U-Net nos cenários de estresse
│   └── audit_unet_top10.py           # "Caçador": Auditoria dinâmica dos 10 maiores alertas 
├── tests/                            # Suíte de validação geométrica e de ingestão
│   ├── test_ingestion.py
│   ├── test_geo_processor.py
│   └── test_processor.py
├── utils/                            # Artefatos gerados (Arquivos não-rastreados por padrão)
│   ├── melhor_modelo_unet.pth        # Pesos congelados (Pós-treinamento)
│   └── auditorias/                   # Saídas visuais gráficas e mapas de confiança
├── requirements.txt                  # Mapeamento estrito de dependências[cite: 26]
└── README.md                         # Esta documentação

```

---

## 🚀 Reprodutibilidade e Configuração do Ambiente

Garantir que o ecossistema seja reproduzível e previsível (fixado globalmente na semente `42`) é uma premissa técnica.

### 1. Clonar e Inicializar o Ambiente

Utilizamos `venv` (ou ferramentas ágeis como `uv`) para isolar as bibliotecas.

```bash
git clone [https://github.com/cristianomendes3/ecoguard-cerrado.git](https://github.com/cristianomendes3/ecoguard-cerrado.git)
cd ecoguard-cerrado

# Criar ambiente virtual
python -m venv venv

# Ativação no Windows (PowerShell)
.\venv\Scripts\activate
# Ativação no Linux/macOS
source venv/bin/activate

# Instalação das dependências
pip install -r requirements.txt

```

### 2. Configurar Variáveis de Ambiente (.env)

Para consultar a base vetorial, crie um arquivo `.env` na raiz do projeto com as suas credenciais da plataforma MapBiomas Alerta:

```env
MAPBIOMAS_EMAIL=seu_email@dominio.com
MAPBIOMAS_PASSWORD=sua_senha_segura

```

### 3. Guia de Execução Sequencial

Toda a arquitetura é executável a partir de comandos modulares focados na raiz do repositório:

**A. Validação Inicial e Teste de Falha (Baseline)**
Rode a suíte de testes de engenharia e comprove a falha dos sistemas antigos (limiares de NDVI):

```bash
pytest tests/ -v
python scripts/evaluate_baseline_stress.py

```

**B. Preparação de Dados e Treinamento**
Gere os lotes espaciais isolando as coordenadas de auditoria (Hold-out / Blacklist) e treine a rede neural (Requer GPU / CUDA):

```bash
python scripts/generate_tiles.py
python scripts/train.py

```

**C. Auditoria e Demonstração Final (Inferência)**
Teste a solidez arquitetural gerando os relatórios visuais multicanais:

```bash
python scripts/evaluate_unet_stress.py
python scripts/audit_unet_top10.py

```

Os resultados de auditoria, matrizes de confiança (Heatmaps) e comparações espaciais serão gerados automaticamente dentro do diretório `utils/auditorias/`.

---

## 👥 Equipe do Projeto

| Nome | Função Principal |
| --- | --- |
| Cristiano Mendes Pinheiro | Líder de equipe |
| Camilla Soares Sousa | Líder de dados |
| Filipe Alves de Sousa | Líder de dados |
| Kaique Pinheiro Ribeiro | Líder de modelagem |
| Carlos André Monteiro do Amaral Filho | Líder de engenharia |
| Francisco Jefferson de Araújo Teixeira | Líder de avaliação |
| João Victor da Fonseca Dionisio | Líder de documentação |

*Desenvolvido como projeto final prático.*

```
