"""Download, inspeção, divisão estratificada e cache das imagens."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split

from src.config import (
    ARQUIVO_DIVISAO,
    ARQUIVO_ZIP,
    CLASSES,
    PASTA_BRUTA,
    PASTA_CACHE,
    PASTA_DADOS,
    RESOLUCOES,
    SEMENTE,
    TAMANHO_ZIP_ESPERADO,
    URL_DATASET,
)

EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp"}


def garantir_pastas() -> None:
    PASTA_DADOS.mkdir(parents=True, exist_ok=True)
    PASTA_CACHE.mkdir(parents=True, exist_ok=True)


def baixar_dataset() -> None:
    """Baixa dataset-resized.zip se o arquivo local não for o ZIP completo."""
    garantir_pastas()
    if ARQUIVO_ZIP.exists() and ARQUIVO_ZIP.stat().st_size >= TAMANHO_ZIP_ESPERADO:
        return
    if ARQUIVO_ZIP.exists():
        ARQUIVO_ZIP.unlink()
    print(f"Baixando TrashNet de {URL_DATASET}")
    with requests.get(URL_DATASET, stream=True, timeout=120) as resposta:
        resposta.raise_for_status()
        with ARQUIVO_ZIP.open("wb") as arquivo:
            for bloco in resposta.iter_content(chunk_size=1 << 20):
                if bloco:
                    arquivo.write(bloco)
    if ARQUIVO_ZIP.stat().st_size < TAMANHO_ZIP_ESPERADO:
        raise RuntimeError("O ZIP baixado está incompleto.")


def extrair_dataset() -> Path:
    baixar_dataset()
    raiz = localizar_raiz_classes(PASTA_BRUTA) if PASTA_BRUTA.exists() else None
    if raiz is not None:
        return raiz
    print(f"Extraindo {ARQUIVO_ZIP}")
    with zipfile.ZipFile(ARQUIVO_ZIP) as arquivo:
        arquivo.extractall(PASTA_BRUTA)
    raiz = localizar_raiz_classes(PASTA_BRUTA)
    if raiz is None:
        raise FileNotFoundError("As seis pastas de classe não foram encontradas no ZIP.")
    return raiz


def localizar_raiz_classes(base: Path) -> Path | None:
    if not base.exists():
        return None
    candidatos = [base, *[p for p in base.rglob("*") if p.is_dir()]]
    for pasta in candidatos:
        if all((pasta / classe).is_dir() for classe in CLASSES):
            return pasta
    return None


def inspecionar_imagens(raiz: Path) -> tuple[pd.DataFrame, list[dict]]:
    """Abre cada arquivo, confere integridade e registra dimensões e modo de cor."""
    registros = []
    problemas = []
    for classe in CLASSES:
        pasta = raiz / classe
        arquivos = sorted(
            p for p in pasta.iterdir() if p.is_file() and p.suffix.lower() in EXTENSOES
        )
        for caminho in arquivos:
            try:
                with Image.open(caminho) as imagem:
                    imagem.verify()
                with Image.open(caminho) as imagem:
                    imagem.load()
                    largura, altura = imagem.size
                    modo = imagem.mode
            except (UnidentifiedImageError, OSError, SyntaxError) as erro:
                problemas.append(
                    {"caminho": str(caminho), "classe": classe, "erro": str(erro)}
                )
                continue
            registros.append(
                {
                    "caminho": str(caminho.resolve()),
                    "classe": classe,
                    "largura": int(largura),
                    "altura": int(altura),
                    "modo": modo,
                }
            )
    tabela = pd.DataFrame(registros)
    return tabela, problemas


def criar_divisao(tabela: pd.DataFrame) -> pd.DataFrame:
    """70% treino, 15% validação e 15% teste, estratificado, semente 42.

    Se a divisão já existir, ela é reutilizada para que todos os experimentos
    e uma nova execução usem exatamente os mesmos arquivos.
    """
    if ARQUIVO_DIVISAO.exists():
        divisao = pd.read_csv(ARQUIVO_DIVISAO)
        return divisao

    treino, temporario = train_test_split(
        tabela,
        test_size=0.30,
        stratify=tabela["classe"],
        random_state=SEMENTE,
    )
    validacao, teste = train_test_split(
        temporario,
        test_size=0.50,
        stratify=temporario["classe"],
        random_state=SEMENTE,
    )
    treino = treino.copy()
    validacao = validacao.copy()
    teste = teste.copy()
    treino["divisao"] = "treino"
    validacao["divisao"] = "validacao"
    teste["divisao"] = "teste"
    divisao = pd.concat([treino, validacao, teste], ignore_index=True)
    divisao.to_csv(ARQUIVO_DIVISAO, index=False)
    return divisao


def contagens(divisao: pd.DataFrame) -> dict:
    quadro = (
        divisao.groupby(["divisao", "classe"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=["treino", "validacao", "teste"])
        .reindex(columns=CLASSES, fill_value=0)
    )
    return {
        divisao_nome: {classe: int(quadro.loc[divisao_nome, classe]) for classe in CLASSES}
        for divisao_nome in quadro.index
    }


def _redimensionar(caminho: str, largura: int, altura: int) -> np.ndarray:
    with Image.open(caminho) as imagem:
        rgb = imagem.convert("RGB")
        rgb = rgb.resize((largura, altura), Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.uint8)


def construir_cache(divisao: pd.DataFrame, nome_resolucao: str) -> dict[str, Path]:
    """Gera arrays uint8 a partir da imagem de referência, uma vez por resolução.

    A conversão para float e a divisão por 255 ficam no carregamento do lote,
    para não alterar o arquivo em disco e para valer igualmente nos três conjuntos.
    """
    largura, altura = RESOLUCOES[nome_resolucao]
    PASTA_CACHE.mkdir(parents=True, exist_ok=True)
    saidas = {}
    for divisao_nome in ("treino", "validacao", "teste"):
        parte = divisao[divisao["divisao"] == divisao_nome].reset_index(drop=True)
        imagens_npy = PASTA_CACHE / f"{divisao_nome}_{nome_resolucao}_x.npy"
        rotulos_npy = PASTA_CACHE / f"{divisao_nome}_{nome_resolucao}_y.npy"
        meta_json = PASTA_CACHE / f"{divisao_nome}_{nome_resolucao}_meta.json"
        if imagens_npy.exists() and rotulos_npy.exists() and meta_json.exists():
            with meta_json.open(encoding="utf-8") as arquivo:
                meta = json.load(arquivo)
            if meta.get("n") == len(parte) and meta.get("largura") == largura:
                saidas[divisao_nome] = imagens_npy
                continue
        imagens = np.empty((len(parte), altura, largura, 3), dtype=np.uint8)
        rotulos = np.empty(len(parte), dtype=np.int64)
        caminhos = []
        for indice, linha in parte.iterrows():
            imagens[indice] = _redimensionar(linha["caminho"], largura, altura)
            rotulos[indice] = CLASSES.index(linha["classe"])
            caminhos.append(linha["caminho"])
        np.save(imagens_npy, imagens)
        np.save(rotulos_npy, rotulos)
        meta_json.write_text(
            json.dumps(
                {
                    "n": len(parte),
                    "largura": largura,
                    "altura": altura,
                    "caminhos": caminhos,
                    "classes": CLASSES,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        saidas[divisao_nome] = imagens_npy
        print(f"Cache {divisao_nome} {nome_resolucao}: {len(parte)} imagens")
    return saidas


def carregar_cache(divisao_nome: str, nome_resolucao: str):
    imagens = np.load(
        PASTA_CACHE / f"{divisao_nome}_{nome_resolucao}_x.npy", mmap_mode="r"
    )
    rotulos = np.load(PASTA_CACHE / f"{divisao_nome}_{nome_resolucao}_y.npy")
    meta = json.loads(
        (PASTA_CACHE / f"{divisao_nome}_{nome_resolucao}_meta.json").read_text(
            encoding="utf-8"
        )
    )
    return imagens, rotulos, meta
