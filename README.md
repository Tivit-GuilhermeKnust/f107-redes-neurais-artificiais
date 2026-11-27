# Classificação de resíduos no TrashNet

Estudo da disciplina Redes Neurais Artificiais: seis experimentos controlados com MLP e CNN no dataset TrashNet (`dataset-resized.zip`, 2.527 imagens, seis classes).

O teste só é calculado depois que os checkpoints foram escolhidos pela perda de validação. A comparação entre modelos usa o F1 macro de validação do checkpoint salvo.

O código, os modelos e os resultados estão em https://github.com/Tivit-GuilhermeKnust/f107-redes-neurais-artificiais.

## Ambiente

O treino usa PyTorch com CUDA. As versões instaladas neste projeto estão em `requirements.txt`.

- Python 3.14
- PyTorch com CUDA 13 (placa usada aqui: NVIDIA GeForce RTX 2070)
- scikit-learn, Pillow, Matplotlib, pandas

Sem GPU, o mesmo código roda em CPU. O experimento em 512×384 fica bem mais lento, e o registro de pico de GPU sai vazio.

## Dados

O script baixa o ZIP oficial se `data/dataset-resized.zip` ainda não existir (cerca de 43 MB):

https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip

Não use outra cópia do Hugging Face: a proposta pede este ZIP para evitar imagens duplicadas. As imagens extraídas e o cache ficam de fora do Git; a divisão (`data/divisao.csv`) entra no repositório.

## Instalação

No Windows, a partir da pasta do projeto:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

O `requirements.txt` aponta o índice de wheels CUDA do PyTorch. Se o `pip` instalar a build `+cpu`, force a build com CUDA:

```powershell
.\.venv\Scripts\python.exe -m pip install --force-reinstall "torch==2.14.1+cu130" "torchvision==0.29.1+cu130" --index-url https://download.pytorch.org/whl/cu130
```

## Pastas

| Pasta | Conteúdo |
| --- | --- |
| `src/` | Preparação, modelos, treino, avaliação e figuras |
| `notebooks/01_analise_exploratoria.ipynb` | Inspeção, distribuição, exemplos e divisão |
| `notebooks/02_resultados.ipynb` | Métricas, figuras e discussão, sem treinar de novo |
| `modelos/` | Os seis checkpoints `.pt` |
| `resultados/` | Históricos, métricas de teste, previsões, figuras e `resumo.json` |
| `data/divisao.csv` | Divisão estratificada 70/15/15, semente 42 |
| `artigo/` | PDF do artigo e o script que o gera |

## Execução

Treino dos seis experimentos, avaliação no teste e figuras:

```powershell
.\.venv\Scripts\python.exe -m src.pipeline
```

Se o checkpoint e o histórico de um experimento já existirem, ele não é treinado de novo. Para refazer tudo:

```powershell
.\.venv\Scripts\python.exe -m src.pipeline --forcar
```

Avaliação sem novo treinamento, a partir dos modelos salvos:

```powershell
.\.venv\Scripts\python.exe -m src.pipeline --so-avaliar
```

Notebooks:

```powershell
.\.venv\Scripts\python.exe montar_notebooks.py
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_analise_exploratoria.ipynb
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_resultados.ipynb
```

Artigo em PDF (no máximo 10 páginas). Antes de enviar no AVA, preencha `AUTORES` e `GITHUB` em `artigo/gerar_artigo.py` e rode:

```powershell
.\.venv\Scripts\python.exe artigo\gerar_artigo.py
```

## Protocolo resumido

- Classes, nesta ordem: glass, paper, cardboard, plastic, metal, trash.
- Entradas: 128×96 para MLP e CNN; a CNN também em 256×192 e 512×384, sem pesos.
- Pesos de classe só nos dois experimentos marcados, calculados no treino (`balanced`).
- Normalização: divisão por 255. Sem aumento de dados nos experimentos controlados.
- Adam; taxa 0,0001 na MLP e 0,001 na CNN; lote 32, ou 16 em 512×384, por causa da memória da GPU; parada pela perda de validação, paciência 8, no máximo 40 épocas, semente 42.
- Métrica principal de seleção: F1 macro de validação do checkpoint. Métricas de teste com `zero_division=0`.
