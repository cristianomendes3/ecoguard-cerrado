import mlflow
import os

# Encontra dinamicamente a pasta onde o MLflow foi instalado no seu ambiente virtual
mlflow_dir = os.path.dirname(mlflow.__file__)
arquivo_alvo = os.path.join(mlflow_dir, "assistant", "skill_installer.py")

try:
    with open(arquivo_alvo, "r", encoding="utf-8") as f:
        conteudo = f.read()

    # Verifica se a importação antiga ainda está lá e faz a substituição
    if "from importlib.abc import Traversable" in conteudo:
        conteudo_corrigido = conteudo.replace(
            "from importlib.abc import Traversable",
            "from importlib.resources.abc import Traversable"  # Caminho correto no Python 3.14+
        )
        with open(arquivo_alvo, "w", encoding="utf-8") as f:
            f.write(conteudo_corrigido)
        print("[SUCESSO] Arquivo do MLflow corrigido para o Python 3.14!")
    else:
        print("[INFO] O arquivo já estava corrigido ou a linha não foi encontrada.")
except Exception as e:
    print(f"[ERRO] Não foi possível corrigir: {e}")