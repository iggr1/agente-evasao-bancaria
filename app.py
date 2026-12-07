import logging
import os
import secrets
import threading
import time
from collections import OrderedDict

from flask import Flask, jsonify, render_template, request, session
from werkzeug.exceptions import RequestEntityTooLarge

from agente import Agente, Conversa, ErroGemini

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
app = Flask(__name__)
app.config.update(SECRET_KEY=os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32),
                  MAX_CONTENT_LENGTH=8192, SESSION_COOKIE_HTTPONLY=True,
                  SESSION_COOKIE_SAMESITE="Lax", SESSION_COOKIE_SECURE=bool(os.getenv("RENDER")))
agente = Agente()
conversas = OrderedDict()
limites = OrderedDict()
ocupadas = set()
trava = threading.Lock()


@app.after_request
def cabecalhos(resposta):
    resposta.headers["X-Content-Type-Options"] = "nosniff"
    resposta.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'; base-uri 'none'"
    return resposta


@app.errorhandler(RequestEntityTooLarge)
def limite_corpo(_erro):
    return jsonify(erro="A mensagem é grande demais."), 413


@app.get("/")
def pagina():
    session.setdefault("chat", secrets.token_urlsafe(18))
    return render_template("index.html")


@app.get("/saude")
def saude():
    return jsonify(status="ok", artefatos="conferidos", gemini_configurado=bool(os.getenv("GEMINI_API_KEY")))


@app.post("/api/reiniciar")
def reiniciar():
    if not request.is_json:
        return jsonify(erro="Envie JSON."), 415
    anterior = session.get("chat")
    with trava:
        if anterior in ocupadas:
            return jsonify(erro="Aguarde a resposta antes de reiniciar."), 409
        conversas.pop(anterior, None)
    session["chat"] = secrets.token_urlsafe(18)
    return jsonify(status="ok")


@app.post("/api/chat")
def chat():
    dados = request.get_json(silent=True)
    mensagem = dados.get("mensagem") if isinstance(dados, dict) else None
    if not isinstance(mensagem, str) or not 1 <= len(mensagem.strip()) <= 1200:
        return jsonify(erro="Envie uma mensagem com até 1.200 caracteres."), 400
    if "chat" not in session:
        session["chat"] = secrets.token_urlsafe(18)
    chave = session["chat"]
    origem = request.remote_addr
    if os.getenv("RENDER"):
        # O proxy de borda acrescenta o endereço do cliente ao fim da lista.
        origem = request.access_route[-1] if request.access_route else origem
    inicio = time.monotonic()
    with trava:
        janela = [t for t in limites.get(origem, []) if inicio - t < 300]
        if len(janela) >= 16:
            return jsonify(erro="Limite temporário de mensagens atingido. Tente novamente em alguns minutos."), 429
        if chave in ocupadas:
            return jsonify(erro="Aguarde a resposta anterior."), 409
        if len(ocupadas) >= 6:
            return jsonify(erro="O agente está ocupado. Tente novamente em instantes."), 503
        limites[origem] = janela + [inicio]
        limites.move_to_end(origem)
        if len(limites) > 1024:
            limites.popitem(last=False)
        conversa = conversas.setdefault(chave, Conversa())
        conversas.move_to_end(chave)
        if len(conversas) > 512:
            descartavel = next(k for k in conversas if k not in ocupadas and k != chave)
            conversas.pop(descartavel)
        ocupadas.add(chave)
    try:
        resultado = agente.responder(mensagem.strip(), conversa)
        logging.info("chat concluído em %.2fs | %s", time.monotonic()-inicio, " > ".join(resultado["etapas"]))
        return jsonify(resultado)
    except ErroGemini as erro:
        logging.warning("chat serviço de linguagem | %s | %.2fs", erro.status, time.monotonic()-inicio)
        if erro.status in (429, 503, "rede/timeout"):
            status = 429 if erro.status == 429 else 503
            return jsonify(erro="O Gemini está indisponível no momento. Tente novamente em 30 segundos."), status
        return jsonify(erro="Não foi possível usar o Gemini. Verifique a configuração e o log do servidor."), 503
    finally:
        with trava:
            ocupadas.discard(chave)


if __name__ == "__main__":
    app.run(port=int(os.getenv("PORT", "8000")))
