"""Executa inspeção, divisão, cache, seis treinos, teste e figuras.

O conjunto de teste só é lido depois que os seis modelos já foram salvos
pela perda de validação.
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone

import pandas as pd
import torch

from src.avaliar import (
    avaliar_experimento,
    escolher_melhor,
    confusoes_principais,
    erros_do_melhor,
    ler_historico,
)
from src.config import (
    ARQUIVO_DIVISAO,
    EXPERIMENTOS,
    PASTA_FIGURAS,
    PASTA_HISTORICOS,
    PASTA_MODELOS,
    PASTA_RESULTADOS,
    RESOLUCOES,
    SEMENTE,
)
from src.dados import (
    construir_cache,
    contagens,
    criar_divisao,
    extrair_dataset,
    inspecionar_imagens,
)
from src import figuras
from src.treino import treinar_experimento


def hardware() -> dict:
    info = {
        "sistema": platform.platform(),
        "processador": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_disponivel": bool(torch.cuda.is_available()),
        "gpu": None,
        "semente": SEMENTE,
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["memoria_gpu_mb"] = int(torch.cuda.get_device_properties(0).total_memory / (1024**2))
    return info


def preparar() -> tuple[pd.DataFrame, dict]:
    raiz = extrair_dataset()
    tabela, problemas = inspecionar_imagens(raiz)
    divisao = criar_divisao(tabela)
    eda = {
        "n_imagens": int(len(tabela)),
        "por_classe": tabela["classe"].value_counts().reindex(
            ["glass", "paper", "cardboard", "plastic", "metal", "trash"]
        ).fillna(0).astype(int).to_dict(),
        "dimensoes": (
            tabela.groupby(["largura", "altura"]).size().reset_index(name="n").to_dict(orient="records")
        ),
        "modos": tabela["modo"].value_counts().astype(int).to_dict(),
        "problemas": problemas,
        "contagens_divisao": contagens(divisao),
        "normalizacao": "pixels RGB convertidos e divididos por 255, sem média nem desvio",
        "interpolacao": "bilinear, a partir da imagem de referência de cada arquivo",
        "aumento_de_dados": "não utilizado nos experimentos controlados",
        "divisao": "70/15/15 estratificada, semente 42, arquivo data/divisao.csv",
    }
    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    (PASTA_RESULTADOS / "eda.json").write_text(
        json.dumps(eda, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    figuras.figura_distribuicao(divisao)
    figuras.figura_exemplos(divisao)
    figuras.figura_tres_resolucoes(divisao)
    for nome in RESOLUCOES:
        construir_cache(divisao, nome)
    return divisao, eda


def treinar_todos(forcar: bool) -> list[dict]:
    PASTA_HISTORICOS.mkdir(parents=True, exist_ok=True)
    PASTA_MODELOS.mkdir(parents=True, exist_ok=True)
    registros = []
    for experimento in EXPERIMENTOS:
        historico_path = PASTA_HISTORICOS / f"{experimento['id']}.json"
        modelo_path = PASTA_MODELOS / f"{experimento['id']}.pt"
        if historico_path.exists() and modelo_path.exists() and not forcar:
            print(f"Reusando {experimento['id']}")
            registros.append(ler_historico(experimento["id"]))
            continue
        print(f"Treinando {experimento['id']}")
        registros.append(treinar_experimento(experimento))
    return registros


def avaliar_todos() -> list[dict]:
    return [avaliar_experimento(experimento) for experimento in EXPERIMENTOS]


def consolidar(historicos: list[dict], testes: list[dict], eda: dict) -> dict:
    melhor = escolher_melhor(historicos)
    erros = erros_do_melhor(melhor["id"])
    teste_melhor = next(item for item in testes if item["id"] == melhor["id"])
    resumo = {
        "gerado_em": datetime.now(timezone.utc).isoformat(),
        "hardware": hardware(),
        "eda": eda,
        "historicos": historicos,
        "testes": testes,
        "melhor_id": melhor["id"],
        "melhor_rotulo": melhor["rotulo"],
        "erros": erros,
        "confusoes": confusoes_principais(teste_melhor["matriz"]),
        "criterio_selecao": (
            "maior F1 macro de validação do checkpoint de menor perda de validação; "
            "desempate por acurácia de validação e, em seguida, menor perda"
        ),
        "criterio_erros": (
            "erros de teste do modelo selecionado, até seis imagens, no máximo duas "
            "por classe real, priorizando a maior probabilidade da classe prevista"
        ),
    }
    (PASTA_RESULTADOS / "resumo.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return resumo


def gerar_figuras_de_resultado(resumo: dict) -> None:
    figuras.figura_curvas(resumo["historicos"])
    figuras.figura_matrizes(resumo["testes"])
    figuras.figura_efeito_resolucao(resumo["historicos"], resumo["testes"])
    figuras.figura_erros(resumo["erros"], resumo["melhor_rotulo"])
    print(f"Figuras em {PASTA_FIGURAS}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline TrashNet MLP/CNN")
    parser.add_argument("--forcar", action="store_true", help="Retreina mesmo se o modelo já existir")
    parser.add_argument("--so-avaliar", action="store_true", help="Não treina; só avalia modelos salvos")
    args = parser.parse_args()

    _, eda = preparar()
    if args.so_avaliar:
        historicos = [ler_historico(item["id"]) for item in EXPERIMENTOS]
    else:
        historicos = treinar_todos(forcar=args.forcar)
    testes = avaliar_todos()
    resumo = consolidar(historicos, testes, eda)
    gerar_figuras_de_resultado(resumo)
    print(f"Divisão: {ARQUIVO_DIVISAO}")
    print(f"Melhor F1 macro de validação: {resumo['melhor_rotulo']}")
    for teste in testes:
        print(
            f"{teste['rotulo']}: acc={teste['acuracia']:.3f} f1={teste['f1_macro']:.3f}"
        )


if __name__ == "__main__":
    main()
