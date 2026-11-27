"""Monta os notebooks de análise e de resultados."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

RAIZ = Path(__file__).resolve().parent
PASTA = RAIZ / "notebooks"


def _nb(celulas: list) -> nbformat.NotebookNode:
    nb = new_notebook(cells=celulas)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    return nb


def analise() -> None:
    celulas = [
        new_markdown_cell(
            """# Análise exploratória — TrashNet

Inspeção do `dataset-resized.zip`: quantidade, dimensões, canais, integridade e a divisão estratificada usada em todos os experimentos. A divisão gravada em `data/divisao.csv` é reutilizada se o arquivo já existir, para não vazar exemplos entre treino, validação e teste."""
        ),
        new_code_cell(
            """from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()))

import pandas as pd
from IPython.display import Image, display, Markdown

from src.dados import criar_divisao, extrair_dataset, inspecionar_imagens, contagens
from src.config import CLASSES

raiz = extrair_dataset()
tabela, problemas = inspecionar_imagens(raiz)
divisao = criar_divisao(tabela)
print("raiz:", raiz)
print("imagens íntegras:", len(tabela))
print("arquivos com falha:", len(problemas))
display(tabela.groupby(["largura", "altura", "modo"]).size().rename("n").reset_index())
display(tabela["classe"].value_counts().reindex(CLASSES).rename("imagens").to_frame())
display(pd.DataFrame(contagens(divisao)).T.reindex(CLASSES))"""
        ),
        new_markdown_cell(
            """## O que a inspeção mostra

Todas as 2.527 imagens abrem como JPEG RGB de 512×384. Não houve arquivo corrompido nem outra dimensão. As seis pastas oficiais foram mantidas, inclusive `trash` (137 imagens), que é a classe rara. Paper é a mais frequente (594).

Os exemplos abaixo foram fotografados sobre fundo claro, com um objeto por imagem. Vidro e plástico aparecem como garrafas translúcidas, com reflexo parecido. Papel e papelão compartilham superfície fibrosa ou impressa; a ondulação do papelão se perde quando a foto é reduzida. Latas de metal trazem rótulo impresso, então a rede pode se prender ao papel do rótulo. Trash mistura materiais — um sachê, por exemplo, tem corpo plástico e texto impresso — e ainda tem poucos exemplos.

Nada disso foi “corrigido” com exclusão de classe ou com aumento de dados. A única preparação, feita depois e só na entrada do modelo, é converter para RGB (já era o modo dos arquivos), redimensionar com interpolação bilinear a partir desta imagem de referência e dividir os pixels por 255. A média e o desvio não foram usados, então não há estatística de treino para vazar."""
        ),
        new_code_cell(
            """from src import figuras
from src.config import PASTA_FIGURAS

figuras.figura_distribuicao(divisao)
figuras.figura_exemplos(divisao)
figuras.figura_tres_resolucoes(divisao)
for nome in ("distribuicao_classes.png", "exemplos_classes.png", "tres_resolucoes.png"):
    display(Markdown(f"**{nome}**"))
    display(Image(filename=str(PASTA_FIGURAS / nome)))"""
        ),
        new_markdown_cell(
            """## Divisão

70% treino, 15% validação e 15% teste, estratificada, semente 42. O corte é feito uma vez e gravado. Os seis treinos e a avaliação leem esse arquivo. Como não há aumento de dados, não existe o risco de uma cópia da mesma foto cair no teste."""
        ),
    ]
    PASTA.mkdir(parents=True, exist_ok=True)
    (PASTA / "01_analise_exploratoria.ipynb").write_text(
        nbformat.writes(_nb(celulas)), encoding="utf-8"
    )


def resultados() -> None:
    celulas = [
        new_markdown_cell(
            """# Resultados dos seis experimentos

Este notebook **não treina**. Ele lê os modelos e os registros já salvos, mostra as métricas de teste e as figuras exigidas. Para repetir só a avaliação:

```
.venv\\Scripts\\python.exe -m src.pipeline --so-avaliar
```"""
        ),
        new_code_cell(
            """from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()))

import json
import pandas as pd
from IPython.display import Image, display, Markdown

from src.config import PASTA_FIGURAS, PASTA_RESULTADOS
from src.interpretacao import (
    conclusao, discutiu_arquiteturas, discutiu_desequilibrio,
    discutiu_erros, discutiu_referencia, discutiu_resolucao, zero_division,
)

resumo = json.loads((PASTA_RESULTADOS / "resumo.json").read_text(encoding="utf-8"))
hist = {item["id"]: item for item in resumo["historicos"]}
teste = {item["id"]: item for item in resumo["testes"]}
ordem = list(hist)

quadro = pd.DataFrame([
    {
        "experimento": hist[i]["rotulo"],
        "acuracia_teste": teste[i]["acuracia"],
        "f1_macro_teste": teste[i]["f1_macro"],
        "f1_macro_val": hist[i]["validacao_modelo_salvo"]["f1_macro"],
        "epoca_salva": hist[i]["epoca_salva"],
        "epocas": hist[i]["epocas_executadas"],
        "parametros": hist[i]["parametros"],
        "MB": hist[i]["tamanho_bytes"] / (1024 ** 2),
        "s_por_epoca": hist[i]["tempo_medio_epoca_s"],
        "min_total": hist[i]["tempo_total_s"] / 60,
        "lote": hist[i]["lote"],
        "pico_gpu_mb": hist[i].get("pico_gpu_mb"),
    }
    for i in ordem
])
display(quadro.round(4))
print("Modelo da análise de erros:", resumo["melhor_rotulo"])
print(zero_division(resumo))"""
        ),
        new_code_cell(
            """linhas = []
for i in ordem:
    for classe in teste[i]["por_classe"]:
        linhas.append({"experimento": hist[i]["rotulo"], **classe})
por_classe = pd.DataFrame(linhas)
display(por_classe.round(4))"""
        ),
        new_code_cell(
            """for nome in (
    "distribuicao_classes.png",
    "exemplos_classes.png",
    "tres_resolucoes.png",
    "curvas_aprendizagem.png",
    "matrizes_confusao.png",
    "efeito_resolucao.png",
    "erros_teste.png",
):
    display(Markdown(f"**{nome}**"))
    display(Image(filename=str(PASTA_FIGURAS / nome)))"""
        ),
        new_code_cell(
            """for titulo, texto in (
    ("Arquiteturas", discutiu_arquiteturas(resumo)),
    ("Desequilíbrio", discutiu_desequilibrio(resumo)),
    ("Resolução e custo", discutiu_resolucao(resumo)),
    ("Erros e aplicação", discutiu_erros(resumo)),
    ("Artigo de referência", discutiu_referencia(resumo)),
    ("Conclusão", conclusao(resumo)),
):
    display(Markdown(f"## {titulo}\\n\\n{texto}"))"""
        ),
    ]
    (PASTA / "02_resultados.ipynb").write_text(nbformat.writes(_nb(celulas)), encoding="utf-8")


if __name__ == "__main__":
    analise()
    resultados()
    print("notebooks em", PASTA)
