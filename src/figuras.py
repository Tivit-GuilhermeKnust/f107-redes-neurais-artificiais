"""Figuras exigidas pela proposta."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from PIL import Image
from matplotlib import pyplot as plt

from src.config import CLASSES, NOMES_CLASSE, PASTA_FIGURAS, RESOLUCOES

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.grid": False,
        "figure.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def _salvar(figura, nome: str):
    PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)
    caminho = PASTA_FIGURAS / nome
    figura.savefig(caminho, dpi=150)
    plt.close(figura)
    return caminho


def figura_distribuicao(divisao: pd.DataFrame):
    ordem = ["treino", "validacao", "teste"]
    rotulos = ["Treino", "Validação", "Teste"]
    contagem = (
        divisao.groupby(["divisao", "classe"]).size().unstack(fill_value=0).reindex(ordem)
    )
    contagem = contagem.reindex(columns=CLASSES, fill_value=0)
    figura, eixo = plt.subplots(figsize=(9.2, 3.6))
    x = np.arange(len(CLASSES))
    largura = 0.25
    for indice, (div, rotulo) in enumerate(zip(ordem, rotulos)):
        eixo.bar(x + (indice - 1) * largura, contagem.loc[div].values, largura, label=rotulo)
    eixo.set_xticks(x)
    eixo.set_xticklabels([f"{c}\n({NOMES_CLASSE[c]})" for c in CLASSES])
    eixo.set_ylabel("Imagens")
    eixo.set_title("Imagens por classe em treino, validação e teste")
    eixo.legend(frameon=False)
    eixo.spines["top"].set_visible(False)
    eixo.spines["right"].set_visible(False)
    return _salvar(figura, "distribuicao_classes.png")


def figura_exemplos(divisao: pd.DataFrame, por_classe: int = 2):
    figura, eixos = plt.subplots(por_classe, len(CLASSES), figsize=(10.5, 3.4))
    for coluna, classe in enumerate(CLASSES):
        amostras = divisao[divisao["classe"] == classe].sort_values("caminho").head(por_classe)
        for linha, (_, registro) in enumerate(amostras.iterrows()):
            eixo = eixos[linha, coluna]
            with Image.open(registro["caminho"]) as imagem:
                eixo.imshow(imagem.convert("RGB"))
            eixo.set_xticks([])
            eixo.set_yticks([])
            if linha == 0:
                eixo.set_title(classe)
    figura.suptitle("Dois exemplos de cada classe (imagem de referência)", y=1.02)
    figura.tight_layout()
    return _salvar(figura, "exemplos_classes.png")


def figura_tres_resolucoes(divisao: pd.DataFrame):
    """A mesma imagem de papelão nas três resoluções de entrada."""
    papelao = divisao[divisao["classe"] == "cardboard"].sort_values("caminho").iloc[0]
    caminho = papelao["caminho"]
    figura, eixos = plt.subplots(1, 3, figsize=(9.2, 3.2))
    with Image.open(caminho) as imagem:
        rgb = imagem.convert("RGB")
        for eixo, (nome, (largura, altura)) in zip(eixos, RESOLUCOES.items()):
            eixo.imshow(rgb.resize((largura, altura), Image.Resampling.BILINEAR))
            eixo.set_title(f"{largura}×{altura}")
            eixo.set_xticks([])
            eixo.set_yticks([])
    figura.suptitle("Mesma imagem de cardboard nas três resoluções", y=1.02)
    figura.tight_layout()
    return _salvar(figura, "tres_resolucoes.png")


def figura_curvas(historicos: list[dict]):
    figura, eixos = plt.subplots(2, 3, figsize=(10.8, 6.4))
    gemeos = []
    for eixo, registro in zip(eixos.ravel(), historicos):
        epocas = np.arange(1, registro["epocas_executadas"] + 1)
        serie = registro["historico"]
        eixo.plot(epocas, serie["perda_treino"], color="#1f77b4")
        eixo.plot(epocas, serie["perda_validacao"], color="#ff7f0e")
        eixo.axvline(registro["epoca_salva"], color="gray", ls="--", lw=0.8)
        eixo.set_title(registro["rotulo"], fontsize=9)
        eixo.set_xlabel("Época")
        eixo.tick_params(labelsize=7)
        eixo2 = eixo.twinx()
        eixo2.plot(epocas, serie["acuracia_treino"], color="#1f77b4", ls=":")
        eixo2.plot(epocas, serie["acuracia_validacao"], color="#ff7f0e", ls=":")
        eixo2.set_ylim(0, 1)
        eixo2.tick_params(labelsize=7)
        gemeos.append(eixo2)
    eixos[0, 0].set_ylabel("Perda")
    eixos[1, 0].set_ylabel("Perda")
    gemeos[2].set_ylabel("Acurácia")
    gemeos[5].set_ylabel("Acurácia")
    figura.legend(
        [
            plt.Line2D([0], [0], color="#1f77b4"),
            plt.Line2D([0], [0], color="#ff7f0e"),
            plt.Line2D([0], [0], color="#1f77b4", ls=":"),
            plt.Line2D([0], [0], color="#ff7f0e", ls=":"),
            plt.Line2D([0], [0], color="gray", ls="--", lw=0.8),
        ],
        ["Perda treino", "Perda validação", "Acurácia treino", "Acurácia validação", "Época salva"],
        loc="upper center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 1.04),
    )
    figura.suptitle("Perda (contínua) e acurácia (pontilhada) por época", y=1.08, fontsize=12)
    figura.tight_layout()
    return _salvar(figura, "curvas_aprendizagem.png")


def figura_matrizes(resultados: list[dict]):
    figura, eixos = plt.subplots(2, 3, figsize=(11, 7.2))
    for eixo, resultado in zip(eixos.ravel(), resultados):
        matriz = np.array(resultado["matriz"], dtype=float)
        soma = matriz.sum(axis=1, keepdims=True)
        percentual = np.divide(matriz, soma, out=np.zeros_like(matriz), where=soma > 0) * 100
        eixo.imshow(percentual, cmap="Blues", vmin=0, vmax=100)
        eixo.set_title(resultado["rotulo"], fontsize=9)
        eixo.set_xticks(range(len(CLASSES)))
        eixo.set_yticks(range(len(CLASSES)))
        eixo.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=7)
        eixo.set_yticklabels(CLASSES, fontsize=7)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                texto = f"{int(matriz[i, j])}\n{percentual[i, j]:.0f}%"
                cor = "white" if percentual[i, j] > 55 else "black"
                eixo.text(j, i, texto, ha="center", va="center", fontsize=6.5, color=cor)
        eixo.set_xlabel("Prevista", fontsize=8)
        eixo.set_ylabel("Real", fontsize=8)
    figura.suptitle("Matrizes de confusão no teste (contagem e % da classe real)", y=1.02)
    figura.tight_layout()
    return _salvar(figura, "matrizes_confusao.png")


def figura_efeito_resolucao(historicos: list[dict], testes: list[dict]):
    ordem = ["cnn_128_sem_pesos", "cnn_256_sem_pesos", "cnn_512_sem_pesos"]
    hist = {item["id"]: item for item in historicos}
    teste = {item["id"]: item for item in testes}
    nomes = ["128×96", "256×192", "512×384"]
    acc = [teste[i]["acuracia"] for i in ordem]
    f1 = [teste[i]["f1_macro"] for i in ordem]
    medio = [hist[i]["tempo_medio_epoca_s"] for i in ordem]
    total = [hist[i]["tempo_total_s"] / 60 for i in ordem]

    figura, (eixo_m, eixo_t) = plt.subplots(1, 2, figsize=(9.2, 3.5))
    x = np.arange(len(nomes))
    largura = 0.35
    eixo_m.bar(x - largura / 2, acc, largura, label="Acurácia")
    eixo_m.bar(x + largura / 2, f1, largura, label="F1 macro")
    eixo_m.set_xticks(x)
    eixo_m.set_xticklabels(nomes)
    eixo_m.set_ylim(0, 1)
    eixo_m.set_title("Desempenho no teste")
    eixo_m.legend(frameon=False)
    eixo_m.set_ylabel("Índice")

    eixo_t.bar(x - largura / 2, medio, largura, label="Tempo médio por época (s)")
    eixo_t.bar(x + largura / 2, total, largura, label="Tempo total (min)")
    eixo_t.set_xticks(x)
    eixo_t.set_xticklabels(nomes)
    eixo_t.set_title("Custo de treinamento")
    eixo_t.legend(frameon=False, fontsize=8)
    figura.suptitle("CNN sem pesos de classe nas três resoluções", y=1.03)
    figura.tight_layout()
    return _salvar(figura, "efeito_resolucao.png")


def figura_erros(erros: list[dict], rotulo_modelo: str):
    if not erros:
        figura, eixo = plt.subplots(figsize=(6, 2))
        eixo.axis("off")
        eixo.set_title(f"{rotulo_modelo}: nenhum erro no teste")
        return _salvar(figura, "erros_teste.png")
    colunas = len(erros)
    figura, eixos = plt.subplots(1, colunas, figsize=(2.15 * colunas, 3.3))
    if colunas == 1:
        eixos = [eixos]
    for eixo, erro in zip(eixos, erros):
        with Image.open(erro["caminho"]) as imagem:
            eixo.imshow(imagem.convert("RGB"))
        eixo.set_xticks([])
        eixo.set_yticks([])
        eixo.set_title(
            f"real: {erro['real']}\nprev.: {erro['prevista']}\np={erro['probabilidade']:.2f}",
            fontsize=8,
        )
    figura.suptitle(f"Erros de teste — {rotulo_modelo}", y=1.05)
    figura.tight_layout()
    return _salvar(figura, "erros_teste.png")
