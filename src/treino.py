"""Treinamento com parada antecipada pela perda de validação."""

from __future__ import annotations

import copy
import gc
import json
import time

import numpy as np
import psutil
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset

from src.config import (
    DELTA_MIN,
    EPOCAS_MAX,
    LOTE_DESEJADO,
    PACIENCIA,
    PASTA_HISTORICOS,
    PASTA_MODELOS,
    RESOLUCOES,
    SEMENTE,
    TAXA_CNN,
    TAXA_MLP,
)
from src.dados import carregar_cache
from src.modelos import contar_parametros, criar_modelo


class ConjuntoImagens(Dataset):
    def __init__(self, imagens: np.ndarray, rotulos: np.ndarray):
        self.imagens = imagens
        self.rotulos = rotulos

    def __len__(self) -> int:
        return int(len(self.rotulos))

    def __getitem__(self, indice: int):
        imagem = np.array(self.imagens[indice], dtype=np.uint8, copy=True)
        tensor = torch.from_numpy(imagem).permute(2, 0, 1).contiguous()
        tensor = tensor.float().div_(255.0)
        return tensor, int(self.rotulos[indice])


def fixar_semente(semente: int = SEMENTE) -> None:
    np.random.seed(semente)
    torch.manual_seed(semente)
    torch.cuda.manual_seed_all(semente)
    # O modo determinístico do cuDNN deixa a convolução em 512×384 lenta demais
    # nesta GPU. A semente ainda fixa a inicialização e a ordem dos lotes.
    torch.backends.cudnn.benchmark = True


def dispositivo() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _carregador(imagens, rotulos, lote: int, embaralhar: bool, descartar_ultimo: bool = False) -> DataLoader:
    gerador = torch.Generator()
    gerador.manual_seed(SEMENTE)
    return DataLoader(
        ConjuntoImagens(imagens, rotulos),
        batch_size=lote,
        shuffle=embaralhar,
        generator=gerador if embaralhar else None,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=descartar_ultimo,
    )


def _epoca(modelo, carregador, criterio, otimizador, device, treinar: bool):
    modelo.train(treinar)
    perdas = []
    previstos = []
    reais = []
    contexto = torch.enable_grad() if treinar else torch.no_grad()
    with contexto:
        for entradas, alvos in carregador:
            entradas = entradas.to(device, non_blocking=True)
            alvos = alvos.to(device, non_blocking=True)
            if treinar:
                otimizador.zero_grad(set_to_none=True)
            logits = modelo(entradas)
            perda = criterio(logits, alvos)
            if treinar:
                perda.backward()
                otimizador.step()
            perdas.append(float(perda.item()) * len(alvos))
            previstos.append(logits.argmax(dim=1).detach().cpu().numpy())
            reais.append(alvos.detach().cpu().numpy())
    y_pred = np.concatenate(previstos)
    y_true = np.concatenate(reais)
    total = len(y_true)
    return {
        "perda": float(sum(perdas) / total),
        "acuracia": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def pesos_da_classe(rotulos: np.ndarray, usar: bool, device: torch.device) -> torch.Tensor | None:
    if not usar:
        return None
    classes = np.arange(6)
    valores = compute_class_weight(class_weight="balanced", classes=classes, y=rotulos)
    return torch.tensor(valores, dtype=torch.float32, device=device)


def treinar_experimento(experimento: dict, lote: int | None = None) -> dict:
    """Treina um experimento do zero e devolve o histórico do modelo salvo."""
    nome_res = experimento["resolucao"]
    largura, altura = RESOLUCOES[nome_res]
    device = dispositivo()
    if lote is None:
        # 32 imagens em 512×384 estouram os 8 GB da GPU e cada época passa de vários minutos.
        lote = 16 if experimento["resolucao"] == "512x384" else LOTE_DESEJADO

    x_tr, y_tr, _ = carregar_cache("treino", nome_res)
    x_va, y_va, _ = carregar_cache("validacao", nome_res)

    while True:
        try:
            return _treinar_lote(experimento, altura, largura, device, lote, x_tr, y_tr, x_va, y_va)
        except RuntimeError as erro:
            sem_memoria = "out of memory" in str(erro).lower()
            if not sem_memoria or lote <= 4 or device.type != "cuda":
                raise
            torch.cuda.empty_cache()
            gc.collect()
            print(
                f"Sem memória com lote {lote} em {experimento['id']}. "
                f"Repetindo do zero com lote {lote // 2}."
            )
            lote = lote // 2


def _treinar_lote(experimento, altura, largura, device, lote, x_tr, y_tr, x_va, y_va) -> dict:
    fixar_semente(SEMENTE)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    modelo = criar_modelo(experimento["modelo"], altura, largura).to(device)
    n_parametros = contar_parametros(modelo)
    pesos = pesos_da_classe(y_tr, experimento["pesos_classe"], device)
    taxa = TAXA_MLP if experimento["modelo"] == "mlp" else TAXA_CNN
    criterio = torch.nn.CrossEntropyLoss(weight=pesos)
    otimizador = torch.optim.Adam(modelo.parameters(), lr=taxa)
    treino_dl = _carregador(x_tr, y_tr, lote, embaralhar=True, descartar_ultimo=True)
    val_dl = _carregador(x_va, y_va, lote, embaralhar=False)

    historico = {
        "perda_treino": [],
        "acuracia_treino": [],
        "perda_validacao": [],
        "acuracia_validacao": [],
        "f1_macro_validacao": [],
        "segundos_epoca": [],
    }
    melhor_perda = float("inf")
    melhor_estado = None
    melhor_epoca = 0
    espera = 0
    inicio = time.perf_counter()

    for epoca in range(1, EPOCAS_MAX + 1):
        t0 = time.perf_counter()
        treino = _epoca(modelo, treino_dl, criterio, otimizador, device, treinar=True)
        val = _epoca(modelo, val_dl, criterio, otimizador, device, treinar=False)
        duracao = time.perf_counter() - t0
        historico["perda_treino"].append(treino["perda"])
        historico["acuracia_treino"].append(treino["acuracia"])
        historico["perda_validacao"].append(val["perda"])
        historico["acuracia_validacao"].append(val["acuracia"])
        historico["f1_macro_validacao"].append(val["f1_macro"])
        historico["segundos_epoca"].append(duracao)
        print(
            f"{experimento['id']} época {epoca:02d} "
            f"perda {treino['perda']:.4f}/{val['perda']:.4f} "
            f"acc {treino['acuracia']:.3f}/{val['acuracia']:.3f} "
            f"f1 {val['f1_macro']:.3f} ({duracao:.1f}s)"
        )
        if val["perda"] < melhor_perda - DELTA_MIN:
            melhor_perda = val["perda"]
            melhor_estado = copy.deepcopy(modelo.state_dict())
            melhor_epoca = epoca
            melhor_metricas = val
            espera = 0
        else:
            espera += 1
            if espera >= PACIENCIA:
                print(f"Parada antecipada na época {epoca}. Melhor época: {melhor_epoca}.")
                break

    if melhor_estado is None:
        raise RuntimeError(f"Nenhum estado salvo em {experimento['id']}.")

    modelo.load_state_dict(melhor_estado)
    tempo_total = time.perf_counter() - inicio
    PASTA_MODELOS.mkdir(parents=True, exist_ok=True)
    PASTA_HISTORICOS.mkdir(parents=True, exist_ok=True)
    caminho_modelo = PASTA_MODELOS / f"{experimento['id']}.pt"
    torch.save(
        {
            "state_dict": modelo.state_dict(),
            "experimento": experimento,
            "altura": altura,
            "largura": largura,
            "epoca_salva": melhor_epoca,
            "semente": SEMENTE,
        },
        caminho_modelo,
    )
    pico_gpu = None
    if device.type == "cuda":
        pico_gpu = float(torch.cuda.max_memory_allocated() / (1024**2))
    pico_ram = float(psutil.Process().memory_info().peak_wset / (1024**2))

    registro = {
        "id": experimento["id"],
        "rotulo": experimento["rotulo"],
        "modelo": experimento["modelo"],
        "resolucao": experimento["resolucao"],
        "largura": largura,
        "altura": altura,
        "pesos_classe": bool(experimento["pesos_classe"]),
        "pesos": None if pesos is None else [float(v) for v in pesos.detach().cpu()],
        "parametros": int(n_parametros),
        "tamanho_bytes": int(caminho_modelo.stat().st_size),
        "epocas_executadas": len(historico["perda_treino"]),
        "epoca_salva": int(melhor_epoca),
        "tempo_total_s": float(tempo_total),
        "tempo_medio_epoca_s": float(np.mean(historico["segundos_epoca"])),
        "lote": int(lote),
        "lote_desejado": LOTE_DESEJADO,
        "taxa_aprendizado": taxa,
        "otimizador": "Adam",
        "perda": "CrossEntropyLoss",
        "paciencia": PACIENCIA,
        "epocas_max": EPOCAS_MAX,
        "semente": SEMENTE,
        "pico_gpu_mb": pico_gpu,
        "pico_ram_mb": pico_ram,
        "dispositivo": str(device),
        "validacao_modelo_salvo": {
            "perda": float(melhor_metricas["perda"]),
            "acuracia": float(melhor_metricas["acuracia"]),
            "f1_macro": float(melhor_metricas["f1_macro"]),
        },
        "historico": historico,
        "medicao_tempo": (
            "time.perf_counter em cada época, somando treino e validação; "
            "exclui download, inspeção e construção do cache"
        ),
    }
    (PASTA_HISTORICOS / f"{experimento['id']}.json").write_text(
        json.dumps(registro, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    del modelo
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return registro
