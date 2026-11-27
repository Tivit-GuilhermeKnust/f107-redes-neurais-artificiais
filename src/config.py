"""Constantes do protocolo experimental descrito na proposta da disciplina."""

from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
PASTA_DADOS = RAIZ / "data"
PASTA_BRUTA = PASTA_DADOS / "dataset-resized"
ARQUIVO_ZIP = PASTA_DADOS / "dataset-resized.zip"
ARQUIVO_DIVISAO = PASTA_DADOS / "divisao.csv"
PASTA_CACHE = PASTA_DADOS / "cache"
PASTA_MODELOS = RAIZ / "modelos"
PASTA_RESULTADOS = RAIZ / "resultados"
PASTA_FIGURAS = PASTA_RESULTADOS / "figuras"
PASTA_HISTORICOS = PASTA_RESULTADOS / "historicos"
PASTA_TESTE = PASTA_RESULTADOS / "teste"
PASTA_PREVISOES = PASTA_RESULTADOS / "previsoes"

URL_DATASET = (
    "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip"
)
TAMANHO_ZIP_ESPERADO = 40_000_000

SEMENTE = 42
CLASSES = ["glass", "paper", "cardboard", "plastic", "metal", "trash"]
NOMES_CLASSE = {
    "glass": "vidro",
    "paper": "papel",
    "cardboard": "papelão",
    "plastic": "plástico",
    "metal": "metal",
    "trash": "outros resíduos",
}

# Largura × altura, conforme a proposta. No Keras a entrada seria altura × largura × canais.
RESOLUCOES = {
    "128x96": (128, 96),
    "256x192": (256, 192),
    "512x384": (512, 384),
}

EPOCAS_MAX = 40
PACIENCIA = 8
TAXA_CNN = 1e-3
TAXA_MLP = 1e-4
LOTE_DESEJADO = 32
DELTA_MIN = 1e-4

EXPERIMENTOS = [
    {
        "id": "mlp_128_sem_pesos",
        "modelo": "mlp",
        "resolucao": "128x96",
        "pesos_classe": False,
        "rotulo": "MLP 128×96 sem pesos",
    },
    {
        "id": "mlp_128_com_pesos",
        "modelo": "mlp",
        "resolucao": "128x96",
        "pesos_classe": True,
        "rotulo": "MLP 128×96 com pesos",
    },
    {
        "id": "cnn_128_sem_pesos",
        "modelo": "cnn",
        "resolucao": "128x96",
        "pesos_classe": False,
        "rotulo": "CNN 128×96 sem pesos",
    },
    {
        "id": "cnn_128_com_pesos",
        "modelo": "cnn",
        "resolucao": "128x96",
        "pesos_classe": True,
        "rotulo": "CNN 128×96 com pesos",
    },
    {
        "id": "cnn_256_sem_pesos",
        "modelo": "cnn",
        "resolucao": "256x192",
        "pesos_classe": False,
        "rotulo": "CNN 256×192 sem pesos",
    },
    {
        "id": "cnn_512_sem_pesos",
        "modelo": "cnn",
        "resolucao": "512x384",
        "pesos_classe": False,
        "rotulo": "CNN 512×384 sem pesos",
    },
]
