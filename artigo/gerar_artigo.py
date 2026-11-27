"""Gera o artigo em PDF, no máximo 10 páginas, a partir de resultados/resumo.json.

Preencha AUTORES e GITHUB antes de enviar o PDF no AVA e rode de novo:

    .venv\\Scripts\\python.exe artigo\\gerar_artigo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fpdf import FPDF
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from src.interpretacao import (  # noqa: E402
    conclusao,
    discutiu_arquiteturas,
    discutiu_desequilibrio,
    discutiu_erros,
    discutiu_referencia,
    discutiu_resolucao,
    zero_division,
)
from src.interpretacao import _f, _int  # noqa: E402

AUTORES: list[tuple[str, str]] = [
    ("Guilherme Freire Knust Sampaio", "2513704"),
    ("Vinicius Nogueira Costa", "2513733"),
    ("Keven da Silva Gonçalves", "2632410"),
    ("Robson Euclides Pereira Barbosa", "2513710"),
]
GITHUB = "https://github.com/Tivit-GuilhermeKnust/f107-redes-neurais-artificiais"

FONTES = Path(r"C:\Windows\Fonts")
SAIDA = RAIZ / "artigo" / "classificacao_residuos_trashnet.pdf"
RESUMO_JSON = RAIZ / "resultados" / "resumo.json"
FIGURAS = RAIZ / "resultados" / "figuras"


def _num(valor: float, casas: int = 3) -> str:
    return _f(valor, casas)


class Artigo(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_xy(self.l_margin, 8)
        self.set_font("TNR", "I", 8)
        self.cell(self.epw, 4, "Classificação de resíduos por imagens no TrashNet", align="R")
        self.set_xy(self.l_margin, self.t_margin)

    def footer(self):
        self.set_y(-12)
        self.set_font("TNR", "", 10)
        self.cell(0, 8, str(self.page_no()), align="R")

    def paragrafo(self, texto: str, tamanho: int = 12, depois: float = 1.4):
        self.set_font("TNR", "", tamanho)
        self.multi_cell(0, 6.2 if tamanho == 12 else 5.4, texto, align="J")
        self.ln(depois)

    def secao(self, titulo: str):
        if self.will_page_break(16):
            self.add_page()
        self.ln(1.5)
        self.set_font("TNR", "B", 12)
        self.multi_cell(0, 6.2, titulo)
        self.ln(0.8)

    def legenda(self, texto: str):
        self.set_font("TNR", "", 9)
        self.multi_cell(0, 4.4, texto, align="C")
        self.ln(1.6)

    def figura(self, nome: str, legenda: str, largura: float = 160):
        caminho = FIGURAS / nome
        with Image.open(caminho) as imagem:
            altura = largura * imagem.size[1] / imagem.size[0]
        if self.will_page_break(altura + 14):
            self.add_page()
        x = self.l_margin + (self.epw - largura) / 2
        self.image(str(caminho), x=x, w=largura)
        self.ln(1)
        self.legenda(legenda)

    def tabela(self, titulo: str, cabecalho: list[str], linhas: list[list[str]], larguras: list[float]):
        altura_bloco = 5 + 4.6 * (1 + len(linhas))
        if self.will_page_break(min(altura_bloco, 40)):
            self.add_page()
        self.set_font("TNR", "B", 10)
        self.multi_cell(0, 5, titulo)
        self.ln(0.6)
        self._linha_tabela(cabecalho, larguras, negrito=True)
        for linha in linhas:
            if self.will_page_break(4.8):
                self._linha_tabela(cabecalho, larguras, negrito=True)
            self._linha_tabela(linha, larguras, negrito=False)
        self.ln(2)

    def _linha_tabela(self, valores: list[str], larguras: list[float], negrito: bool):
        self.set_font("TNR", "B" if negrito else "", 7)
        self.set_fill_color(230, 230, 230)
        for texto, largura in zip(valores, larguras):
            self.cell(largura, 4.6, texto, border=1, align="C", fill=negrito)
        self.ln()


def _carregar() -> dict:
    return json.loads(RESUMO_JSON.read_text(encoding="utf-8"))


def _suporte(resumo: dict) -> str:
    classes = resumo["testes"][0]["por_classe"]
    return ", ".join(f"{item['classe']} {item['suporte']}" for item in classes)


def gerar() -> Path:
    resumo = _carregar()
    pdf = Artigo(format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(25, 22, 18)
    for estilo, arquivo in (("", "times.ttf"), ("B", "timesbd.ttf"), ("I", "timesi.ttf"), ("BI", "timesbi.ttf")):
        pdf.add_font("TNR", estilo, str(FONTES / arquivo))
    pdf.add_page()

    pdf.set_font("TNR", "B", 14)
    pdf.multi_cell(0, 6.6, "Classificação de resíduos por imagens: comparação entre MLP e CNN no TrashNet", align="C")
    pdf.ln(2)
    pdf.set_font("TNR", "", 11)
    if AUTORES:
        for nome, matricula in AUTORES:
            pdf.cell(0, 5.5, f"{nome}  —  matrícula {matricula}", align="C", new_x="LMARGIN", new_y="NEXT")
    else:
        pdf.set_font("TNR", "B", 11)
        pdf.multi_cell(
            0,
            5.4,
            "Autores: preencher nome completo e matrícula de cada integrante em artigo/gerar_artigo.py (lista AUTORES) e gerar o PDF novamente.",
            align="C",
        )
    pdf.ln(1)
    pdf.set_font("TNR", "", 10)
    pdf.multi_cell(0, 5, f"Repositório: {GITHUB}", align="C")
    pdf.ln(2)

    pdf.set_font("TNR", "B", 12)
    pdf.cell(0, 6, "Resumo", new_x="LMARGIN", new_y="NEXT")
    hardware = resumo["hardware"]
    gpu = hardware.get("gpu") or "CPU"
    pdf.paragrafo(
        "Este trabalho compara um perceptron de múltiplas camadas e uma rede convolucional na classificação "
        "das seis classes do TrashNet (vidro, papel, papelão, plástico, metal e outros resíduos). A divisão "
        "estratificada 70/15/15, com semente 42, foi fixada antes dos treinos. Seis experimentos cruzam "
        "arquitetura, uso de pesos de classe e, na CNN, três resoluções de entrada. A seleção entre modelos "
        "usa o F1 macro de validação; o teste só entra depois que os checkpoints estão escolhidos. "
        f"O treino foi executado em {gpu}, com PyTorch {hardware['torch']}. Os pesos de classe alteram o "
        "compromisso com a classe trash, e o aumento de resolução precisa ser lido junto com o tempo por época. "
        "O fundo branco e o objeto único do dataset limitam o uso das redes em fotografias de situações reais.",
        tamanho=11,
        depois=1,
    )
    pdf.set_font("TNR", "I", 11)
    pdf.multi_cell(
        0,
        5.2,
        "Palavras-chave: redes neurais; classificação de imagens; TrashNet; redes convolucionais; desequilíbrio de classes.",
        align="J",
    )

    pdf.secao("1 Introdução")
    pdf.paragrafo(
        "Separar resíduos a partir de uma fotografia é uma tarefa de classificação em que o material nem sempre "
        "é óbvio: uma garrafa pode ser de vidro ou de plástico, e uma embalagem pode misturar os dois. O dataset "
        "TrashNet reúne 2.527 imagens de seis categorias e se tornou um exemplo recorrente para comparar métodos "
        "de visão computacional (YANG; THUNG, 2016). A categoria trash, com 137 imagens, é bem menor do que paper, "
        "com 594, e por isso o estudo também serve para observar o efeito do desequilíbrio."
    )
    pdf.paragrafo(
        "O objetivo é comparar MLP e CNN em condições equivalentes, verificar se pesos inversamente proporcionais "
        "à frequência melhoram trash sem desmontar as outras classes, e medir se entradas maiores na CNN pagam "
        "o tempo adicional de treino. Não se exige um acerto mínimo. A pergunta é o que muda quando se altera "
        "um fator de cada vez: a arquitetura, o peso da perda ou a resolução."
    )

    pdf.secao("2 Materiais e métodos")
    pdf.paragrafo(
        "Usou-se exclusivamente o arquivo dataset-resized.zip do repositório TrashNet, com 2.527 imagens JPEG "
        "em 512×384 pixels e três canais RGB. A inspeção abriu todos os arquivos, conferiu a leitura e registrou "
        "dimensão e modo de cor. Nenhuma imagem estava ilegível e não houve duplicata além das seis pastas oficiais. "
        "As classes e as quantidades são glass 501, paper 594, cardboard 403, plastic 482, metal 410 e trash 137."
    )
    pdf.paragrafo(
        "A divisão reservou 70% para treino, 15% para validação e 15% para teste, com estratificação pela classe "
        "e semente 42 (train_test_split do scikit-learn, em dois cortes: 30% e depois metade desse bloco). "
        "O arquivo data/divisao.csv foi gravado e reutilizado em todos os experimentos, de modo que uma imagem "
        "não muda de conjunto. Não houve aumento de dados. Assim, nenhuma variação da mesma foto atravessa a "
        "fronteira entre treino e avaliação."
    )
    pdf.paragrafo(
        "Cada imagem foi convertida para RGB e redimensionada, a partir do arquivo de referência, para a entrada "
        "do experimento, com interpolação bilinear. A normalização divide cada canal por 255. Não se usou média "
        "nem desvio padrão. As dimensões citadas são largura × altura; no tensor do PyTorch a ordem é canal, "
        "altura e largura. A ordem das classes nas matrizes é glass, paper, cardboard, plastic, metal, trash."
    )
    eda = resumo["eda"]["contagens_divisao"]
    pdf.paragrafo(
        "A contagem realizada ficou em treino/validação/teste: "
        + "; ".join(
            f"{classe} {eda['treino'][classe]}/{eda['validacao'][classe]}/{eda['teste'][classe]}"
            for classe in ("glass", "paper", "cardboard", "plastic", "metal", "trash")
        )
        + f". O suporte do teste, igual para os seis modelos, é {_suporte(resumo)}."
    )
    pdf.paragrafo(
        "A MLP achata os pixels de 128×96×3 e usa duas camadas ocultas, com 256 e 128 neurônios, ReLU e dropout "
        "de 0,3 (SRIVASTAVA et al., 2014), seguidas de seis saídas. A CNN tem três blocos de convolução 3×3 com "
        "32, 64 e 128 filtros, normalização em lote (IOFFE; SZEGEDY, 2015), ReLU e max-pooling 2×2. Um global "
        "average pooling (LIN; CHEN; YAN, 2013) reduz cada mapa a um valor antes de uma camada densa de 64 "
        "neurônios, dropout de 0,3 e da saída. Com isso, o número de parâmetros da CNN não muda com a resolução."
    )
    pdf.paragrafo(
        "A perda é a entropia cruzada. Quando o experimento pede pesos, eles seguem o esquema balanced do "
        "scikit-learn, n / (6 · n_c), calculado só com o treino e aplicado à mesma semente e à mesma inicialização "
        "do experimento sem pesos. O otimizador é Adam (KINGMA; BA, 2015). A CNN usa taxa 0,001. A MLP usa "
        "0,0001: a primeira camada densa recebe 36.864 entradas, e a taxa da CNN, nesse fan-in, "
        "tende a levar a rede para a classe mais frequente. O lote é 32. Na entrada 512×384 ele começa em 16, para caber na GPU de 8 GB; "
        "se a GPU recusa o lote, o experimento recomeça do zero com a metade. A parada antecipada observa a perda "
        "de validação, com paciência de 8 épocas, máximo de 40, e restaura os pesos da melhor época. Entre os seis "
        "checkpoints, a análise de erros usa o maior F1 macro de validação. O teste não entra nessa escolha. "
        f"Hardware: {hardware.get('processador') or 'CPU'}; GPU: {gpu}; Python {hardware['python']}; "
        f"PyTorch {hardware['torch']}."
    )

    pdf.secao("3 Resultados")
    pdf.paragrafo(
        "A Figura 1 mostra o desequilíbrio e a preservação das proporções nos três conjuntos. A Figura 2 traz "
        "dois exemplos de cada classe e a mesma imagem de cardboard nas três entradas. Vidro e plástico são, "
        "em geral, garrafas translúcidas; papel e papelão compartilham superfície impressa ou fibrosa; o metal "
        "costuma ser uma lata com rótulo; trash mistura materiais. O fundo é quase sempre branco."
    )
    pdf.figura(
        "distribuicao_classes.png",
        "Figura 1 — Quantidade de imagens por classe em treino, validação e teste. Fonte: elaborada pelos autores (2026).",
        150,
    )
    pdf.figura(
        "exemplos_classes.png",
        "Figura 2 — Dois exemplos de cada classe, na imagem de referência. Fonte: TrashNet; montagem dos autores (2026).",
        160,
    )
    pdf.figura(
        "tres_resolucoes.png",
        "Figura 3 — A mesma imagem de cardboard em 128×96, 256×192 e 512×384. Fonte: elaborada pelos autores (2026).",
        150,
    )

    hist = {item["id"]: item for item in resumo["historicos"]}
    teste = {item["id"]: item for item in resumo["testes"]}
    ordem = [item["id"] for item in resumo["historicos"]]
    pdf.tabela(
        "Tabela 1 — Desempenho do checkpoint salvo. O F1 macro de validação escolhe o modelo da análise de erros.",
        ["Experimento", "Acurácia teste", "F1 macro teste", "F1 macro val.", "Época salva"],
        [
            [
                hist[i]["rotulo"],
                _num(teste[i]["acuracia"]),
                _num(teste[i]["f1_macro"]),
                _num(hist[i]["validacao_modelo_salvo"]["f1_macro"]),
                str(hist[i]["epoca_salva"]),
            ]
            for i in ordem
        ],
        [52, 28, 30, 30, 20],
    )
    pdf.tabela(
        "Tabela 2 — Custo. O tempo de cada época inclui treino e validação e exclui a preparação dos dados.",
        ["Experimento", "Parâm.", "MB", "Épocas", "s/época", "Total (min)", "Lote", "GPU MB"],
        [
            [
                hist[i]["rotulo"].replace(" sem pesos", " s/ pesos").replace(" com pesos", " c/ pesos"),
                _int(hist[i]["parametros"]),
                _num(hist[i]["tamanho_bytes"] / (1024**2), 1),
                str(hist[i]["epocas_executadas"]),
                _num(hist[i]["tempo_medio_epoca_s"], 2),
                _num(hist[i]["tempo_total_s"] / 60, 2),
                str(hist[i]["lote"]),
                "—" if not hist[i].get("pico_gpu_mb") else _num(hist[i]["pico_gpu_mb"], 0),
            ]
            for i in ordem
        ],
        [42, 22, 14, 16, 16, 22, 12, 16],
    )
    pdf.paragrafo(zero_division(resumo), tamanho=11, depois=1)
    pdf.paragrafo(
        "A Tabela 3 detalha precisão, recall, F1 e suporte no teste. O suporte se repete porque o conjunto "
        "de teste é o mesmo. A Figura 4 mostra perda e acurácia por época; a linha tracejada é a época restaurada. "
        "A Figura 5 reúne as matrizes com a contagem e o percentual da linha.",
        tamanho=11,
    )

    classes = ["glass", "paper", "cardboard", "plastic", "metal", "trash"]
    linhas_classe = []
    for identificador in ordem:
        for item in teste[identificador]["por_classe"]:
            linhas_classe.append(
                [
                    hist[identificador]["rotulo"].replace(" sem pesos", " s/p").replace(" com pesos", " c/p"),
                    item["classe"],
                    _num(item["precisao"], 2),
                    _num(item["recall"], 2),
                    _num(item["f1"], 2),
                    str(item["suporte"]),
                ]
            )
    pdf.tabela(
        "Tabela 3 — Precisão, recall, F1 e suporte por classe no teste, na ordem exigida.",
        ["Experimento", "Classe", "Precisão", "Recall", "F1", "Suporte"],
        linhas_classe,
        [48, 28, 22, 20, 18, 20],
    )
    pdf.figura(
        "curvas_aprendizagem.png",
        "Figura 4 — Perda (linha contínua) e acurácia (linha pontilhada) de treino e validação. A tracejada vertical marca a época salva. Fonte: elaborada pelos autores (2026).",
        160,
    )
    pdf.figura(
        "matrizes_confusao.png",
        "Figura 5 — Matrizes de confusão no teste. Cada célula traz a contagem e o percentual da classe real (linha). Fonte: elaborada pelos autores (2026).",
        160,
    )
    pdf.figura(
        "efeito_resolucao.png",
        "Figura 6 — CNN sem pesos: acurácia e F1 macro no teste, tempo médio por época e tempo total, nas três resoluções. Fonte: elaborada pelos autores (2026).",
        155,
    )
    if (FIGURAS / "erros_teste.png").exists():
        pdf.figura(
            "erros_teste.png",
            f"Figura 7 — Erros de teste de {resumo['melhor_rotulo']}, com classe real, classe prevista e probabilidade da prevista. Fonte: elaborada pelos autores (2026).",
            160,
        )

    pdf.secao("4 Discussão")
    pdf.paragrafo(discutiu_arquiteturas(resumo))
    pdf.paragrafo(discutiu_desequilibrio(resumo))
    pdf.paragrafo(discutiu_resolucao(resumo))
    pdf.paragrafo(discutiu_erros(resumo))
    pdf.paragrafo(discutiu_referencia(resumo))
    pdf.paragrafo(
        "Uma busca de hiperparâmetros, com aumento de dados restrito ao treino, ficaria de fora dos seis "
        "experimentos controlados e seria registrada à parte. Ela não foi executada aqui, para não misturar "
        "um fator extra com a comparação de arquitetura, peso e resolução."
    )

    pdf.secao("5 Conclusão")
    pdf.paragrafo(conclusao(resumo))

    pdf.secao("Referências")
    referencias = [
        "IOFFE, Sergey; SZEGEDY, Christian. Batch normalization: accelerating deep network training by reducing internal covariate shift. In: INTERNATIONAL CONFERENCE ON MACHINE LEARNING, 2015. Proceedings [...]. Lille: PMLR, 2015. p. 448-456.",
        "KINGMA, Diederik P.; BA, Jimmy. Adam: a method for stochastic optimization. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS, 2015, San Diego. Proceedings [...]. 2015.",
        "LIN, Min; CHEN, Qiang; YAN, Shuicheng. Network in network. arXiv:1312.4400, 2013.",
        "PASZKE, Adam et al. PyTorch: an imperative style, high-performance deep learning library. In: ADVANCES IN NEURAL INFORMATION PROCESSING SYSTEMS, 33., 2019. Proceedings [...]. 2019.",
        "PEDREGOSA, Fabian et al. Scikit-learn: machine learning in Python. Journal of Machine Learning Research, v. 12, p. 2825-2830, 2011.",
        "SRIVASTAVA, Nitish et al. Dropout: a simple way to prevent neural networks from overfitting. Journal of Machine Learning Research, v. 15, n. 1, p. 1929-1958, 2014.",
        "THUNG, Gary; YANG, Mindy. TrashNet. 2016. Disponível em: https://github.com/garythung/trashnet. Acesso em: 27 nov. 2026.",
        "YANG, Mindy; THUNG, Gary. Classification of trash for recyclability status. Stanford: CS229 Machine Learning, 2016. Disponível em: http://cs229.stanford.edu/proj2016/report/ThungYang-ClassificationOfTrashForRecyclabilityStatus-report.pdf. Acesso em: 27 nov. 2026.",
    ]
    for texto in referencias:
        pdf.set_font("TNR", "", 10)
        pdf.multi_cell(0, 4.8, texto, align="L")
        pdf.ln(1.1)

    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(SAIDA))
    print(f"{SAIDA} — {pdf.page_no()} páginas")
    if pdf.page_no() > 10:
        print("ATENÇÃO: o PDF passou de 10 páginas.")
    return SAIDA


if __name__ == "__main__":
    gerar()
