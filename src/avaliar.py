"""Avaliação no conjunto de teste, depois de escolhidos os modelos."""

from __future__ import annotations

import json

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from src.config import (
    CLASSES,
    PASTA_HISTORICOS,
    PASTA_MODELOS,
    PASTA_PREVISOES,
    PASTA_TESTE,
)
from src.dados import carregar_cache
from src.modelos import criar_modelo
from src.treino import ConjuntoImagens, dispositivo


def carregar_modelo(identificador: str, device: torch.device) -> torch.nn.Module:
    pacote = torch.load(PASTA_MODELOS / f"{identificador}.pt", map_location=device, weights_only=False)
    modelo = criar_modelo(pacote["experimento"]["modelo"], pacote["altura"], pacote["largura"])
    modelo.load_state_dict(pacote["state_dict"])
    modelo.to(device)
    modelo.eval()
    return modelo


def prever(identificador: str, nome_resolucao: str) -> dict:
    device = dispositivo()
    modelo = carregar_modelo(identificador, device)
    imagens, rotulos, meta = carregar_cache("teste", nome_resolucao)
    carregador = DataLoader(
        ConjuntoImagens(imagens, rotulos),
        batch_size=32,
        shuffle=False,
        num_workers=0,
    )
    probabilidades = []
    with torch.no_grad():
        for entradas, _ in carregador:
            logits = modelo(entradas.to(device))
            probabilidades.append(torch.softmax(logits, dim=1).cpu().numpy())
    proba = np.concatenate(probabilidades, axis=0)
    pred = proba.argmax(axis=1)
    return {
        "y_true": rotulos.astype(int),
        "y_pred": pred.astype(int),
        "proba": proba.astype(np.float32),
        "caminhos": meta["caminhos"],
    }


def metricas_de(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    precisao, recall, f1, suporte = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(len(CLASSES))),
        zero_division=0,
    )
    por_classe = []
    for indice, classe in enumerate(CLASSES):
        por_classe.append(
            {
                "classe": classe,
                "precisao": float(precisao[indice]),
                "recall": float(recall[indice]),
                "f1": float(f1[indice]),
                "suporte": int(suporte[indice]),
            }
        )
    matriz = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    predicoes_por_classe = matriz.sum(axis=0)
    return {
        "acuracia": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "por_classe": por_classe,
        "matriz": matriz.astype(int).tolist(),
        "classe_sem_previsao": [CLASSES[i] for i, n in enumerate(predicoes_por_classe) if n == 0],
        "zero_division": 0,
        "relatorio": classification_report(
            y_true,
            y_pred,
            labels=list(range(len(CLASSES))),
            target_names=CLASSES,
            zero_division=0,
        ),
    }


def avaliar_experimento(experimento: dict) -> dict:
    previsao = prever(experimento["id"], experimento["resolucao"])
    metricas = metricas_de(previsao["y_true"], previsao["y_pred"])
    PASTA_TESTE.mkdir(parents=True, exist_ok=True)
    PASTA_PREVISOES.mkdir(parents=True, exist_ok=True)
    saida = {"id": experimento["id"], "rotulo": experimento["rotulo"], **metricas}
    (PASTA_TESTE / f"{experimento['id']}.json").write_text(
        json.dumps({k: v for k, v in saida.items() if k != "relatorio"}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    np.savez_compressed(
        PASTA_PREVISOES / f"{experimento['id']}.npz",
        y_true=previsao["y_true"],
        y_pred=previsao["y_pred"],
        proba=previsao["proba"],
        caminhos=np.array(previsao["caminhos"]),
    )
    return saida


def ler_historico(identificador: str) -> dict:
    return json.loads((PASTA_HISTORICOS / f"{identificador}.json").read_text(encoding="utf-8"))


def escolher_melhor(historicos: list[dict]) -> dict:
    """Maior F1 macro de validação do checkpoint salvo. Empate: maior acurácia, depois menor perda."""

    def chave(item: dict):
        val = item["validacao_modelo_salvo"]
        return (val["f1_macro"], val["acuracia"], -val["perda"])

    return max(historicos, key=chave)


def erros_do_melhor(identificador: str, limite: int = 6) -> list[dict]:
    """Até seis erros de teste, no máximo dois por classe real, priorizando a maior confiança."""
    arquivo = np.load(PASTA_PREVISOES / f"{identificador}.npz", allow_pickle=True)
    y_true = arquivo["y_true"]
    y_pred = arquivo["y_pred"]
    proba = arquivo["proba"]
    caminhos = arquivo["caminhos"]
    candidatos = []
    for indice in range(len(y_true)):
        if int(y_true[indice]) == int(y_pred[indice]):
            continue
        prevista = int(y_pred[indice])
        candidatos.append(
            {
                "caminho": str(caminhos[indice]),
                "real": CLASSES[int(y_true[indice])],
                "prevista": CLASSES[prevista],
                "probabilidade": float(proba[indice, prevista]),
            }
        )
    candidatos.sort(key=lambda item: item["probabilidade"], reverse=True)
    escolhidos = []
    por_classe: dict[str, int] = {}
    for item in candidatos:
        if por_classe.get(item["real"], 0) >= 2:
            continue
        escolhidos.append(item)
        por_classe[item["real"]] = por_classe.get(item["real"], 0) + 1
        if len(escolhidos) == limite:
            break
    if len(escolhidos) < limite:
        ja = {item["caminho"] for item in escolhidos}
        for item in candidatos:
            if item["caminho"] in ja:
                continue
            escolhidos.append(item)
            if len(escolhidos) == limite:
                break
    return escolhidos


def confusoes_principais(matriz: list[list[int]], limite: int = 5) -> list[dict]:
    pares = []
    for i, linha in enumerate(matriz):
        for j, valor in enumerate(linha):
            if i == j or valor == 0:
                continue
            pares.append({"real": CLASSES[i], "prevista": CLASSES[j], "n": int(valor)})
    pares.sort(key=lambda item: item["n"], reverse=True)
    return pares[:limite]
