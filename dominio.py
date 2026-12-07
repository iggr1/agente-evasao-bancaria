"""Consultas autorizadas, modelo e base de conhecimento do agente."""
import json
import math
import unicodedata

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from treinar import CAT, DATA, FEATURES, NUM, TARGET

ROTULOS = dict(CreditScore="pontuação de crédito", Geography="país", Gender="gênero",
    Age="idade", Tenure="tempo de relacionamento em anos", Balance="saldo",
    NumOfProducts="quantidade de produtos", HasCrCard="cartão de crédito",
    IsActiveMember="membro ativo", EstimatedSalary="salário estimado", Exited="evasão")
CATEGORIAS = {"Geography": {"France":"França", "Germany":"Alemanha", "Spain":"Espanha"},
    "Gender": {"Female":"feminino", "Male":"masculino"},
    "HasCrCard": {0:"sem cartão", 1:"com cartão"},
    "IsActiveMember": {0:"inativo", 1:"ativo"}, "Exited": {0:"permaneceu", 1:"saiu"}}
GRUPOS = (*CATEGORIAS, "NumOfProducts", "Tenure")
BIN = ("HasCrCard", "IsActiveMember", "Exited")
INTEIRAS = ("CreditScore", "Age", "Tenure", "NumOfProducts", *BIN)
OPERADORES = {"eq": ("eq", "="), "ne": ("ne", "≠"), "gt": ("gt", ">"),
              "ge": ("ge", "≥"), "lt": ("lt", "<"), "le": ("le", "≤")}
OPERACOES = ("resumo", "contagem", "taxa_evasao", "media", "mediana", "minimo",
             "maximo", "soma", "desvio", "correlacao", "distribuicao")


def normalizar(valor):
    return "".join(c for c in unicodedata.normalize("NFKD", str(valor).lower())
                   if not unicodedata.combining(c)).strip()


def fmt(valor, casas=2):
    return f"{valor:,.{casas}f}".translate(str.maketrans(",.", ".,"))


def rotular(campo, valor):
    if campo in CATEGORIAS and valor in CATEGORIAS[campo]:
        return CATEGORIAS[campo][valor]
    if isinstance(valor, (int, float, np.number)):
        return fmt(valor, 0 if campo in INTEIRAS else 2)
    return str(valor)


def converter(campo, valor):
    if campo in CAT:
        for chave, texto in CATEGORIAS[campo].items():
            if normalizar(valor) in (normalizar(chave), normalizar(texto)):
                return chave
        raise ValueError("escolha " + ", ".join(CATEGORIAS[campo].values()))
    if campo in BIN:
        aliases = {"sim": 1, "nao": 0, "yes": 1, "no": 0, "true": 1, "false": 0}
        aliases.update({normalizar(v): k for k, v in CATEGORIAS[campo].items()})
        valor = aliases.get(normalizar(valor), valor)
    if isinstance(valor, str):
        valor = valor.replace(" ", "")
        if "," in valor:
            valor = valor.replace(".", "").replace(",", ".")
    try:
        numero = float(valor)
    except (ValueError, TypeError, OverflowError):
        raise ValueError("informe um número") from None
    if not math.isfinite(numero) or abs(numero) > 1e12:
        raise ValueError("informe um número finito e dentro de uma ordem de grandeza plausível")
    if campo in INTEIRAS and not numero.is_integer():
        raise ValueError("informe um número inteiro")
    return int(numero) if campo in INTEIRAS else numero


def para_o_modelo(pipeline, entrada):
    linha = pd.DataFrame([entrada], columns=FEATURES)
    return pipeline["preprocessamento"].transform(linha)


class Banco:
    def __init__(self):
        self.df = pd.read_csv(DATA / "dataset_legivel.csv")
        self.modelo = joblib.load(DATA / "modelo.joblib")
        self.metricas = json.loads((DATA / "metricas.json").read_text(encoding="utf-8"))
        self.faixas = {c: (self.df[c].min(), self.df[c].max()) for c in NUM}
        self.escala = {c: max(b - a, 1) for c, (a, b) in self.faixas.items()}
        self.trechos = [(t["busca"], t["texto"]) for t in json.loads(
            (DATA / "conhecimento.json").read_text(encoding="utf-8"))]
        self.trechos += [
            ("total dataset tamanho registros clientes proporção evasão desbalanceamento", self.resumo(self.df)),
            ("métricas desempenho modelo sensibilidade recall acurácia precisão f1 auc quantos falsos negativos",
             self.desempenho()),
        ]
        for campo in (*CAT, *BIN[:-1]):
            self.trechos.append((f"{ROTULOS[campo]} divisão grupos taxa evasão",
                self.estatistica({"operacao":"taxa_evasao","grupo":campo})[0]))
        for campo in (*CAT, *NUM, TARGET):
            if campo in self.faixas:
                baixo, alto = self.faixas[campo]
                fato = f"Faixa de {ROTULOS[campo]}: {rotular(campo, baixo)} a {rotular(campo, alto)}."
            else:
                fato = f"Valores de {ROTULOS[campo]}: {', '.join(CATEGORIAS[campo].values())}."
            self.trechos.append((ROTULOS[campo], fato))
        for campo in ("Age", "Balance", "IsActiveMember"):
            self.trechos.append((f"correlação {ROTULOS[campo]} evasão associação",
                self.estatistica({"operacao":"correlacao","campo":campo})[0]))
        self.busca = TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2), sublinear_tf=True)
        self.indice = self.busca.fit_transform([2 * (chave + " ") + texto for chave, texto in self.trechos])
        self.conferir()

    def conferir(self):
        amostras = json.loads((DATA / "amostra_conferencia.json").read_text(encoding="utf-8"))
        for amostra in amostras:
            entrada = amostra["entrada"]
            vetor = para_o_modelo(self.modelo, entrada)
            rede = self.modelo["modelo"]
            np.testing.assert_allclose(vetor[0], amostra["transformada"], rtol=1e-8, atol=1e-10)
            np.testing.assert_allclose(rede.predict_proba(vetor)[0, 1], amostra["probabilidade"], atol=1e-10)
            assert int(rede.predict(vetor)[0]) == amostra["classe"]

    def recuperar(self, pergunta):
        notas = cosine_similarity(self.busca.transform([pergunta]), self.indice)[0]
        return [self.trechos[i][1] for i in notas.argsort()[::-1][:3] if notas[i] > 0]

    def desempenho(self):
        m = self.metricas
        return (f"MLP no teste: acurácia {fmt(100*m['acuracia'])}%, precisão {fmt(100*m['precisao'])}%, "
                f"recall {fmt(100*m['recall'])}%, F1 {fmt(m['f1'],4)} e ROC AUC {fmt(m['auc'],4)}. "
                f"Detectou {fmt(m['tp'],0)} das {fmt(m['tp']+m['fn'],0)} evasões e deixou passar {fmt(m['fn'],0)}.")

    @staticmethod
    def resumo(base):
        sairam = base.Exited.sum()
        return (f"{fmt(len(base),0)} clientes: {fmt(sairam,0)} saíram ({fmt(100*base.Exited.mean())}%) "
                f"e {fmt(len(base)-sairam,0)} permaneceram ({fmt(100*(1-base.Exited.mean()))}%).")

    def estatistica(self, plano):
        operacao = plano.get("operacao")
        campo, grupo = plano.get("campo"), plano.get("grupo")
        if operacao not in OPERACOES or campo not in [None, *ROTULOS] or grupo not in [None, *GRUPOS]:
            raise ValueError("Especifique a estatística, a coluna ou o grupo usando os campos do dataset.")
        base = self.df
        condicoes = []
        for f in plano.get("filtros", [])[:6]:
            coluna = f.get("campo")
            op = f.get("op")
            if coluna not in ROTULOS or op not in OPERADORES or (coluna in CAT and op not in ("eq", "ne")):
                raise ValueError("Esse filtro não é compatível com a coluna.")
            valor = converter(coluna, f.get("valor"))
            metodo, sinal = OPERADORES[op]
            base = base[getattr(base[coluna], metodo)(valor)]
            condicoes.append(f"{ROTULOS[coluna]} {sinal} {rotular(coluna, valor)}")
        recorte = " · ".join(condicoes) or "base completa"
        if base.empty:
            return [f"Nenhum registro corresponde ao recorte ({recorte})."]
        if operacao == "distribuicao":
            grupo = grupo or campo
            if grupo not in GRUPOS:
                raise ValueError("Para distribuição, escolha país, gênero, evasão, cartão, atividade, produtos ou tempo de relacionamento.")
            trechos = [f"{rotular(grupo, k)}: {fmt(n,0)} de {fmt(len(base),0)} ({fmt(100*n/len(base))}%)"
                      for k, n in base[grupo].value_counts().items()]
            return [f"Distribuição por {ROTULOS[grupo]} ({recorte}) — " + " | ".join(trechos) + "."]

        funcoes = {"media": ("Média", "mean"), "mediana": ("Mediana", "median"),
                   "minimo": ("Mínimo", "min"), "maximo": ("Máximo", "max"),
                   "soma": ("Soma", "sum"), "desvio": ("Desvio padrão amostral", "std")}
        partes, taxas = [], {}
        for chave, fatia in (base.groupby(grupo, sort=True) if grupo else [(None, base)]):
            prefixo = rotular(grupo, chave) + ": " if grupo else ""
            if operacao == "resumo":
                fato = self.resumo(fatia)
            elif operacao == "contagem":
                fato = f"{fmt(len(fatia),0)} clientes."
            elif operacao == "taxa_evasao":
                taxa = fatia.Exited.mean()
                fato = f"{fmt(fatia.Exited.sum(),0)} de {fmt(len(fatia),0)} saíram ({fmt(100*taxa)}%)."
                if grupo:
                    taxas[f"{ROTULOS[grupo]} {rotular(grupo, chave)}" if grupo in NUM and grupo not in BIN
                          else rotular(grupo, chave)] = taxa
            elif operacao == "correlacao":
                if campo not in NUM:
                    raise ValueError("Escolha um atributo numérico para correlacionar com a evasão.")
                valor = fatia[campo].corr(fatia.Exited) if len(fatia)>1 and fatia[campo].nunique()>1 and fatia.Exited.nunique()>1 else np.nan
                fato = (f"Correlação de Pearson entre {ROTULOS[campo]} e evasão: {fmt(valor,4)}."
                        if np.isfinite(valor) else "Correlação indisponível por falta de variação no recorte.")
            else:
                if campo not in NUM:
                    raise ValueError("Escolha um atributo numérico para este cálculo.")
                label, metodo = funcoes[operacao]
                valor = getattr(fatia[campo], metodo)()
                fato = (f"{label} de {ROTULOS[campo]}: {fmt(valor)} (n = {fmt(len(fatia),0)})."
                        if np.isfinite(valor) else "Amostra insuficiente para calcular essa estatística.")
            partes.append(prefixo + fato)
        resultado = f"Recorte: {recorte}. " + " | ".join(partes)
        if len(taxas) > 1:
            maior = max(taxas.values())
            destaques = [nome for nome, taxa in taxas.items() if taxa == maior]
            resultado += f" Maior taxa observada: {', '.join(destaques)} ({fmt(100*maior)}%)."
        return [resultado]

    def validar(self, perfil):
        validos, erros, alertas = {}, [], []
        limites = {"Age": (18, 120), "CreditScore": (0, 1000), "Tenure": (0, 102),
                   "NumOfProducts": (1, math.inf), "Balance": (0, math.inf),
                   "EstimatedSalary": (0, math.inf), "HasCrCard": (0, 1), "IsActiveMember": (0, 1)}
        for campo in FEATURES:
            if campo not in perfil:
                continue
            try:
                valor = converter(campo, perfil[campo])
                if campo in limites:
                    minimo, maximo = limites[campo]
                    if not minimo <= valor <= maximo:
                        raise ValueError("valor inválido para o domínio deste dataset")
                validos[campo] = valor
                if campo in self.faixas:
                    minimo, maximo = self.faixas[campo]
                    if not minimo <= valor <= maximo:
                        alertas.append(f"{ROTULOS[campo]} fora da faixa observada "
                            f"({rotular(campo, minimo)} a {rotular(campo, maximo)}).")
            except ValueError as erro:
                erros.append(f"{ROTULOS[campo]}: {erro}.")
        if "Age" in validos and "Tenure" in validos and validos["Tenure"] > validos["Age"]:
            erros.append("O tempo de relacionamento não pode superar a idade.")
        return validos, erros, alertas

    def prever(self, perfil, alertas):
        vetor = para_o_modelo(self.modelo, perfil)
        rede = self.modelo["modelo"]
        prob = float(rede.predict_proba(vetor)[0, 1])
        classe = int(rede.predict(vetor)[0])
        distancia = pd.Series(0., index=self.df.index)
        for c in FEATURES:
            if c in CAT or c in BIN:
                distancia += self.df[c].ne(perfil[c]).astype(float)
            else:
                distancia += (self.df[c] - perfil[c]).abs() / self.escala[c]
        vizinhos = self.df.loc[distancia.nsmallest(30).index]
        taxa = vizinhos.Exited.mean()
        discrepancia = abs(taxa - prob) >= .25
        cautela = ("A estimativa diverge da frequência observada nesses casos." if discrepancia else
                   "A frequência local é apenas uma referência do conjunto histórico.")
        faixas = " e ".join(f"{ROTULOS[c]} de {rotular(c,vizinhos[c].min())} a {rotular(c,vizinhos[c].max())}"
                           for c in ("Age", "Balance"))
        return [
            f"Classe prevista: {'evasão' if classe else 'permanência'}. Probabilidade estimada de evasão: {fmt(100*prob)}%.",
            f"Entre os {len(vizinhos)} perfis históricos mais próximos, {int(vizinhos.Exited.sum())} saíram "
            f"({fmt(100*taxa)}%). Faixas desse grupo: {faixas}. {cautela}",
            self.desempenho(),
            "A probabilidade não foi calibrada. O perfil individual pode ter outro desfecho, especialmente "
            "quando há valores fora da faixa histórica ou quando os exemplos próximos são pouco representativos.",
            *alertas,
        ]
