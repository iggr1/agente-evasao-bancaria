const form = document.querySelector("#compose");
const input = document.querySelector("#message");
const log = document.querySelector("#log");
const submit = document.querySelector("#submit");
const reset = document.querySelector("#reset");
const suggestions = Array.from(document.querySelectorAll(".suggestions button"));
const welcome = log.firstElementChild.cloneNode(true);

function message(author, text, kind = "", steps = []) {
  const article = document.createElement("article");
  article.className = `message ${kind}`;
  const name = document.createElement("strong");
  const paragraph = document.createElement("p");
  name.textContent = author;
  paragraph.textContent = text;
  article.append(name, paragraph);
  if (steps.length) {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    const list = document.createElement("ul");
    summary.textContent = "🔧 Etapas usadas";
    for (const step of steps) {
      const item = document.createElement("li");
      item.textContent = step;
      list.append(item);
    }
    details.append(summary, list);
    article.append(details);
  }
  log.append(article);
  log.scrollTop = log.scrollHeight;
  return article;
}

function busy(active) {
  for (const button of [submit, reset, ...suggestions]) button.disabled = active;
}

async function post(path, body) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(55000),
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.erro || "O servidor não pôde concluir o pedido.");
  return payload;
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  const text = input.value.trim();
  if (!text || submit.disabled) return;
  input.value = "";
  busy(true);
  message("Você", text, "user");
  const waiting = message("Agente", "Consultando…");
  try {
    const result = await post("/api/chat", { mensagem: text });
    waiting.remove();
    message("Agente", result.resposta, "", result.etapas);
  } catch (error) {
    waiting.remove();
    message("Agente", error.name === "TimeoutError" ? "A consulta excedeu o tempo de resposta." :
      (error instanceof SyntaxError ? "O servidor não respondeu. Tente novamente." : error.message), "error");
    if (!input.value) input.value = text;
  } finally {
    busy(false);
    input.focus();
  }
});

for (const button of suggestions) {
  button.addEventListener("click", () => {
    input.value = button.textContent;
    form.requestSubmit();
  });
}

reset.addEventListener("click", async () => {
  busy(true);
  try {
    await post("/api/reiniciar", {});
    log.replaceChildren(welcome.cloneNode(true));
    input.value = "";
  } catch (error) {
    message("Agente", error.message, "error");
  } finally {
    busy(false);
    input.focus();
  }
});
