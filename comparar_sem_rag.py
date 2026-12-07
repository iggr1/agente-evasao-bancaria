"""Executa as mesmas três perguntas no Gemini com o agente e sem contexto."""
import json
import time
from pathlib import Path

from agente import Agente, Conversa, ErroGemini, gemini

PERGUNTAS = [
    "Dos clientes do Bank Customer Churn Prediction usado no trabalho, quantos saíram e qual foi a taxa de evasão?",
    "Qual foi a taxa de evasão em cada país no dataset utilizado no trabalho?",
    "Qual foi o recall da MLP no teste e quantas evasões o modelo deixou passar?",
]
SEM_RAG = ("Responda em português brasileiro, de forma curta. Você não tem acesso aos dados, artefatos "
           "ou resultados do trabalho. Diga quando faltar evidência para responder e não invente números.")


if __name__ == "__main__":
    agente = Agente()
    registros = []
    for pergunta in PERGUNTAS:
        item = {"pergunta":pergunta}
        for modo in ("com_rag", "sem_rag"):
            inicio = time.monotonic()
            try:
                resultado = (agente.responder(pergunta, Conversa()) if modo == "com_rag" else
                    {"resposta":gemini(SEM_RAG, {"pergunta":pergunta}), "etapas":["Gerar · Gemini sem contexto"]})
            except ErroGemini as erro:
                resultado = {"erro":str(erro)}
            item[modo] = {**resultado, "segundos":round(time.monotonic()-inicio, 2)}
        registros.append(item)
    texto = json.dumps(registros, ensure_ascii=False, indent=2)
    Path("comparacao_real.json").write_text(texto, encoding="utf-8")
    print(texto)
