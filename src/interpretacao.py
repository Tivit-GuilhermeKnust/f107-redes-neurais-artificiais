"""Textos de resultados e discussão, preenchidos com os números salvos.

O artigo e o notebook de resultados usam as mesmas frases para não divergir.
"""

from __future__ import annotations


def _f(valor: float, casas: int = 3) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def _pct(valor: float) -> str:
    return _f(valor * 100, 1)


def _int(valor: int) -> str:
    return f"{int(valor):,}".replace(",", ".")


def _par(resumo: dict, identificador: str) -> tuple[dict, dict]:
    historico = next(item for item in resumo["historicos"] if item["id"] == identificador)
    teste = next(item for item in resumo["testes"] if item["id"] == identificador)
    return historico, teste


def _classe(teste: dict, classe: str) -> dict:
    return next(item for item in teste["por_classe"] if item["classe"] == classe)


def _folga(historico: dict) -> float:
    indice = historico["epoca_salva"] - 1
    treino = historico["historico"]["acuracia_treino"][indice]
    validacao = historico["historico"]["acuracia_validacao"][indice]
    return treino - validacao


def _frase_folga(nome: str, folga: float) -> str:
    pontos = _pct(folga)
    if folga >= 0.15:
        return (
            f"Na época salva, a acurácia de treino da {nome} ficou {pontos} pontos "
            f"percentuais acima da validação, um sinal claro de sobreajuste."
        )
    if folga >= 0.05:
        return (
            f"Na época salva, a acurácia de treino da {nome} ficou {pontos} pontos "
            f"percentuais acima da validação, um sobreajuste moderado."
        )
    if folga >= 0:
        return (
            f"Na época salva, treino e validação da {nome} ficaram próximos "
            f"(diferença de {pontos} pontos percentuais)."
        )
    return (
        f"Na época salva, a acurácia de validação da {nome} ficou { _pct(-folga) } "
        f"pontos percentuais acima da de treino."
    )


def _efeito_peso(nome: str, antes: dict, depois: dict) -> str:
    f1_antes = antes["f1_macro"]
    f1_depois = depois["f1_macro"]
    trash_antes = _classe(antes, "trash")
    trash_depois = _classe(depois, "trash")
    papel_antes = _classe(antes, "paper")
    papel_depois = _classe(depois, "paper")
    delta_f1 = f1_depois - f1_antes
    delta_recall = trash_depois["recall"] - trash_antes["recall"]
    delta_prec = trash_depois["precisao"] - trash_antes["precisao"]
    if delta_f1 >= 0.01 and delta_recall >= 0.05:
        saldo = "o F1 macro e o recall de trash subiram juntos"
    elif delta_recall > 0.02 and delta_f1 < -0.01:
        saldo = (
            "trash passou a ser mais recuperada, mas o F1 macro caiu, "
            "porque o ganho na classe rara não compensou as perdas nas demais"
        )
    elif delta_recall > 0.02 and abs(delta_f1) < 0.01:
        saldo = "o recall de trash subiu sem mudança relevante do F1 macro"
    elif delta_recall < -0.02:
        saldo = "o recall de trash caiu, de modo que o peso não favoreceu a classe rara neste treino"
    else:
        saldo = "o efeito sobre trash e sobre o F1 macro foi pequeno"
    return (
        f"Na {nome}, o F1 macro de teste passou de {_f(f1_antes)} para {_f(f1_depois)}. "
        f"Em trash, o recall foi de {_f(trash_antes['recall'])} para {_f(trash_depois['recall'])} "
        f"e a precisão de {_f(trash_antes['precisao'])} para {_f(trash_depois['precisao'])} "
        f"(variações de {_f(delta_recall)} e {_f(delta_prec)}). "
        f"Em paper, a classe mais numerosa, o F1 foi de {_f(papel_antes['f1'])} "
        f"para {_f(papel_depois['f1'])}. Em conjunto, {saldo}."
    )


def discutiu_arquiteturas(resumo: dict) -> str:
    mlp_h, mlp_t = _par(resumo, "mlp_128_sem_pesos")
    cnn_h, cnn_t = _par(resumo, "cnn_128_sem_pesos")
    mlp_hp, mlp_tp = _par(resumo, "mlp_128_com_pesos")
    cnn_hp, cnn_tp = _par(resumo, "cnn_128_com_pesos")
    if cnn_t["f1_macro"] >= mlp_t["f1_macro"]:
        ordem = (
            f"Sem pesos de classe, a CNN superou a MLP no teste "
            f"(F1 macro {_f(cnn_t['f1_macro'])} e acurácia {_f(cnn_t['acuracia'])}, "
            f"contra {_f(mlp_t['f1_macro'])} e {_f(mlp_t['acuracia'])})."
        )
    else:
        ordem = (
            f"Sem pesos de classe, a MLP superou a CNN no teste "
            f"(F1 macro {_f(mlp_t['f1_macro'])} e acurácia {_f(mlp_t['acuracia'])}, "
            f"contra {_f(cnn_t['f1_macro'])} e {_f(cnn_t['acuracia'])})."
        )
    return (
        f"As duas arquiteturas foram treinadas em 128×96 com o mesmo otimizador, "
        f"o mesmo lote inicial, a mesma semente e a mesma regra de parada. "
        f"A taxa da MLP é 0,0001 e a da CNN é 0,001, porque a primeira camada densa "
        f"recebe a imagem inteira vetorizada; com a taxa da CNN, esse fan-in tende a "
        f"colapsar o treino na classe mais frequente. "
        f"{ordem} A MLP recebe 36.864 valores por imagem e tem "
        f"{_int(mlp_h['parametros'])} parâmetros, quase todos na primeira camada densa. "
        f"A CNN tem {_int(cnn_h['parametros'])} parâmetros e reutiliza filtros de 3×3. "
        f"{'O compartilhamento desses filtros é coerente com a vantagem da CNN neste teste.' if cnn_t['f1_macro'] >= mlp_t['f1_macro'] else 'Mesmo com filtros compartilhados, esta CNN ficou atrás da MLP no teste.'} "
        f"{_frase_folga('MLP sem pesos', _folga(mlp_h))} "
        f"{_frase_folga('CNN sem pesos', _folga(cnn_h))} "
        f"A linha vertical de cada painel marca a época restaurada, a de menor perda de validação. "
        f"Com pesos de classe, a comparação no teste fica em F1 macro "
        f"{_f(mlp_tp['f1_macro'])} para a MLP e {_f(cnn_tp['f1_macro'])} para a CNN, "
        f"com acurácias {_f(mlp_tp['acuracia'])} e {_f(cnn_tp['acuracia'])}. "
        f"{_frase_folga('MLP com pesos', _folga(mlp_hp))} "
        f"{_frase_folga('CNN com pesos', _folga(cnn_hp))} "
        f"A perda numérica dos treinos com peso não deve ser comparada à dos treinos sem peso: "
        f"a função deixa de ser a média simples dos exemplos."
    )


def discutiu_desequilibrio(resumo: dict) -> str:
    _, mlp_s = _par(resumo, "mlp_128_sem_pesos")
    _, mlp_c = _par(resumo, "mlp_128_com_pesos")
    _, cnn_s = _par(resumo, "cnn_128_sem_pesos")
    _, cnn_c = _par(resumo, "cnn_128_com_pesos")
    hist_c, _ = _par(resumo, "cnn_128_com_pesos")
    pesos = hist_c.get("pesos") or []
    if pesos:
        texto_pesos = (
            "Os pesos usados na CNN, na ordem glass, paper, cardboard, plastic, metal e trash, foram "
            + ", ".join(_f(valor, 2) for valor in pesos)
            + ". Trash recebe o maior peso porque é a classe com menos exemplos de treino."
        )
    else:
        texto_pesos = "Os pesos seguem o esquema balanced, calculado só no treino."
    return (
        f"O desequilíbrio foi tratado na função de perda, não por descarte de trash nem por "
        f"aumento de dados. {texto_pesos} "
        f"{_efeito_peso('MLP', mlp_s, mlp_c)} "
        f"{_efeito_peso('CNN', cnn_s, cnn_c)} "
        f"Como a precisão e o recall de trash partem de um suporte pequeno, uma diferença de "
        f"poucos exemplos muda bastante os dois índices. O F1 macro continua sendo a leitura "
        f"mais justa entre os seis experimentos, porque não deixa paper dominar a conclusão."
    )


def discutiu_resolucao(resumo: dict) -> str:
    ids = ["cnn_128_sem_pesos", "cnn_256_sem_pesos", "cnn_512_sem_pesos"]
    nomes = ["128×96", "256×192", "512×384"]
    pares = [_par(resumo, identificador) for identificador in ids]
    f1 = [teste["f1_macro"] for _, teste in pares]
    acc = [teste["acuracia"] for _, teste in pares]
    medio = [hist["tempo_medio_epoca_s"] for hist, _ in pares]
    total = [hist["tempo_total_s"] for hist, _ in pares]
    params = pares[0][0]["parametros"]
    ganho = f1[2] - f1[0]
    razao = medio[2] / medio[0] if medio[0] else float("inf")
    if ganho < -0.01:
        julgamento = (
            "A resolução de 512×384 piorou o F1 macro em relação a 128×96. "
            "O tempo extra não foi compensado."
        )
    elif ganho < 0.015:
        julgamento = (
            "O desempenho no teste praticamente não melhorou com a resolução, "
            "então o custo adicional não se justificou neste protocolo."
        )
    elif ganho >= 0.03 and razao <= 4:
        julgamento = (
            "O ganho de F1 macro foi relevante e o tempo não cresceu na mesma proporção "
            "dos pixels, então a resolução maior compensou o custo neste hardware."
        )
    else:
        julgamento = (
            "Houve algum ganho de F1 macro, mas o tempo por época cresceu mais do que "
            "esse ganho. A resolução de 512×384 não é a escolha mais eficiente do estudo."
        )
    picos = []
    for hist, nome in zip((item[0] for item in pares), nomes):
        if hist.get("pico_gpu_mb"):
            picos.append(f"{nome}: {_f(hist['pico_gpu_mb'], 0)} MB")
    pico_txt = (
        " O pico de memória da GPU, medido por torch.cuda.max_memory_allocated em cada experimento, foi "
        + "; ".join(picos)
        + "."
        if picos
        else " O pico de GPU não pôde ser medido porque o treino não usou CUDA."
    )
    lotes = ", ".join(
        f"{nome} com lote {hist['lote']}" + ("" if hist["lote"] == hist["lote_desejado"] else " (reduzido por memória)")
        for (hist, _), nome in zip(pares, nomes)
    )
    return (
        f"A mesma CNN, sem pesos e com pesos iniciais novos, foi treinada em {', '.join(nomes)}. "
        f"O global average pooling mantém {_int(params)} parâmetros nas três entradas: muda o custo "
        f"de calcular os mapas, não o tamanho do classificador. "
        f"No teste, a acurácia foi {_f(acc[0])}, {_f(acc[1])} e {_f(acc[2])}, "
        f"e o F1 macro foi {_f(f1[0])}, {_f(f1[1])} e {_f(f1[2])}. "
        f"O tempo médio por época foi {_f(medio[0], 2)} s, {_f(medio[1], 2)} s e {_f(medio[2], 2)} s, "
        f"e o tempo total foi {_f(total[0] / 60, 2)} min, {_f(total[1] / 60, 2)} min e "
        f"{_f(total[2] / 60, 2)} min. A época em 512×384 levou cerca de {_f(razao, 1)} vezes "
        f"a época em 128×96. Os lotes foram {lotes}. {julgamento}{pico_txt} "
        f"O tempo exclui download, inspeção e montagem do cache; cada época medida inclui "
        f"treino e validação."
    )


def discutiu_erros(resumo: dict) -> str:
    pares = resumo.get("confusoes") or []
    if not pares:
        trocas = "Não houve confusões fora da diagonal no modelo selecionado."
    else:
        pedacos = [
            f"{item['real']} prevista como {item['prevista']} ({item['n']} imagens)"
            for item in pares[:4]
        ]
        trocas = "As trocas mais frequentes no teste foram: " + "; ".join(pedacos) + "."
    nomes = " ".join(f"{item['real']}/{item['prevista']}" for item in pares[:4])
    explicacoes = []
    if "glass" in nomes and "plastic" in nomes:
        explicacoes.append(
            "Vidro e plástico aparecem muitas vezes como garrafas translúcidas sobre o mesmo fundo claro, "
            "com reflexos parecidos."
        )
    if "paper" in nomes and "cardboard" in nomes:
        explicacoes.append(
            "Papel e papelão são superfícies de celulose, às vezes impressas, e a ondulação do papelão "
            "some quando a imagem é reduzida."
        )
    if "metal" in nomes and ("plastic" in nomes or "glass" in nomes or "paper" in nomes):
        explicacoes.append(
            "Latas trazem rótulo impresso e borda metálica, então o modelo pode se prender ao papel do rótulo "
            "ou ao brilho, que também existe no vidro e no plástico."
        )
    if "trash" in nomes:
        explicacoes.append(
            "Trash reúne objetos de materiais mistos, como sachês com corpo plástico e rótulo impresso, "
            "e ainda tem o menor suporte de teste."
        )
    if not explicacoes:
        explicacoes.append(
            "As confusões acompanham semelhanças de forma, brilho e material, não um erro isolado de rótulo."
        )
    n_erros = len(resumo.get("erros") or [])
    if n_erros == 0:
        amostra = "O modelo selecionado não errou nenhuma imagem de teste."
    else:
        amostra = (
            f"A figura de erros mostra {n_erros} exemplos incorretos do modelo com maior F1 macro "
            f"de validação ({resumo['melhor_rotulo']}), com a classe real, a prevista e a "
            f"probabilidade atribuída à prevista. A seleção priorizou erros de alta confiança, "
            f"com no máximo duas imagens por classe real."
        )
    return (
        f"O modelo escolhido para a análise de erros foi {resumo['melhor_rotulo']}, "
        f"pelo maior F1 macro de validação do checkpoint salvo. {trocas} "
        + " ".join(explicacoes)
        + " "
        + amostra
        + " O TrashNet não representa uma lixeira real: cada foto traz um objeto só, em geral "
        "centrado, sobre fundo branco e com iluminação controlada. Não há oclusão, mistura de "
        "resíduos nem o enquadramento de um telefone em uso. Trash, além de rara, funciona como "
        "categoria residual. Um modelo bom neste conjunto pode falhar assim que o fundo, a escala "
        "ou a quantidade de objetos mudam."
    )


def discutiu_referencia(resumo: dict) -> str:
    melhor = next(item for item in resumo["testes"] if item["id"] == resumo["melhor_id"])
    return (
        f"Yang e Thung (2016) relatam cerca de 63% de acurácia com SVM nas seis classes e cerca de "
        f"22% com uma CNN treinada em cinco classes, depois de excluir trash por causa do "
        f"desequilíbrio. O melhor modelo deste estudo, no teste, chegou a acurácia "
        f"{_f(melhor['acuracia'])} e F1 macro {_f(melhor['f1_macro'])}. Esses números não medem "
        f"o mesmo experimento. Aqui as seis classes foram mantidas, inclusive trash; a divisão foi "
        f"70/15/15 estratificada com semente 42; as entradas foram de 128×96 a 512×384; e o treino "
        f"usou Adam, entropia cruzada e parada pela perda de validação. O README do TrashNet menciona "
        f"um resultado posterior de cerca de 75% com CNN. Esse valor pertence à continuação dos "
        f"experimentos no repositório, não ao artigo publicado em 2016."
    )


def conclusao(resumo: dict) -> str:
    _, cnn = _par(resumo, "cnn_128_sem_pesos")
    _, mlp = _par(resumo, "mlp_128_sem_pesos")
    _, cnn512 = _par(resumo, "cnn_512_sem_pesos")
    if cnn["f1_macro"] >= mlp["f1_macro"]:
        arquitetura = "em 128×96, a CNN foi mais adequada do que a MLP de pixels vetorizados"
    else:
        arquitetura = "em 128×96, a MLP ficou à frente da CNN neste conjunto e nesta configuração"
    ganho = cnn512["f1_macro"] - cnn["f1_macro"]
    if ganho < 0.015:
        resolucao = "ampliar a imagem até 512×384 não pagou o tempo extra de treino"
    else:
        resolucao = (
            f"a resolução de 512×384 alterou o F1 macro em {_f(ganho)} em relação a 128×96, "
            f"um ganho que precisa ser lido junto com o tempo por época"
        )
    return (
        f"O protocolo controlado mostra que {arquitetura}, e que {resolucao}. "
        f"Os pesos de classe mudaram o compromisso entre trash e as classes mais frequentes, "
        f"sem eliminar a confusão entre materiais parecidos. As evidências sugerem, como passo "
        f"seguinte, busca de taxa, filtros e dropout separada dos seis treinos, aumento de dados "
        f"apenas no treino e mais exemplos de trash. Transferência de aprendizagem pode subir o "
        f"acerto, mas não substitui os experimentos controlados. Antes de usar o modelo em fotos "
        f"de uma situação real, seria necessário avaliar cenas com vários objetos, oclusão e fundo variado."
    )


def zero_division(resumo: dict) -> str:
    ocorrencias = [
        f"{item['rotulo']} ({', '.join(item['classe_sem_previsao'])})"
        for item in resumo["testes"]
        if item.get("classe_sem_previsao")
    ]
    if not ocorrencias:
        return (
            "As métricas usam zero_division=0, que devolve zero quando precisão ou recall "
            "ficariam indefinidos. No teste estratificado todas as classes têm suporte positivo "
            "e todos os modelos previram cada classe ao menos uma vez, então o parâmetro não "
            "substituiu uma divisão por zero."
        )
    return (
        "As métricas usam zero_division=0. Houve classe sem nenhuma previsão, e nesses casos "
        "a precisão foi registrada como zero: " + "; ".join(ocorrencias) + "."
    )
