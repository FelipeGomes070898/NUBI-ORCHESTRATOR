"""Provedores de IA para a Nubi: qualquer endpoint compatível com a API da OpenAI (``/v1/chat/completions`` e ``/v1/models``).

Serve para o OmniRoute (um roteador que junta muitos provedores: OAuth, chave de API, planos gratuitos, locais…), LM Studio, Ollama, vLLM,
OpenRouter e semelhantes. A Nubi só consulta o provedor quando você configurou e autorizou (modo «auto» ou «sempre»); o que é enviado é
a sua pergunta e os trechos do código/README encontrados — nunca a chave nem arquivos do projeto. A chave fica só no servidor.
"""
from __future__ import annotations

import httpx


class ProviderError(RuntimeError):
    pass


def normalize_base(url: str) -> str:
    u = (url or "").strip().rstrip("/")
    if not u:
        raise ProviderError("Informe a URL do provedor (ex.: http://localhost:20128/v1).")
    if not u.startswith(("http://", "https://")):
        u = "http://" + u
    if not u.endswith("/v1") and "/v1/" not in u + "/" and not u.rsplit("/", 1)[-1].startswith("v"):
        u += "/v1"
    return u


class Provider:
    def __init__(self, base_url: str, api_key: str = "", model: str = "", timeout: float = 90.0):
        self.base = normalize_base(base_url)
        self.key = api_key or ""
        self.model = model or ""
        self.timeout = timeout

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = f"Bearer {self.key}"
        return h

    def _err(self, r: httpx.Response) -> ProviderError:
        try:
            j = r.json()
            msg = (j.get("error") or {}).get("message") if isinstance(j.get("error"), dict) else j.get("error") or j.get("message")
        except Exception:  # noqa: BLE001
            msg = r.text[:200]
        hint = {401: " Confira a chave de API.", 403: " A chave não tem permissão.", 404: " Confira a URL (geralmente termina em /v1) e o nome do modelo.",
                429: " Limite de uso do provedor atingido; tente de novo mais tarde."}.get(r.status_code, "")
        return ProviderError(f"O provedor respondeu {r.status_code}: {msg or 'sem detalhes'}.{hint}")

    def models(self) -> list[str]:
        try:
            r = httpx.get(f"{self.base}/models", headers=self._headers(), timeout=min(self.timeout, 20))
        except httpx.HTTPError as e:
            raise ProviderError(f"Não consegui falar com o provedor em {self.base}: {e}. Se o painel roda no Colab, o provedor precisa estar acessível de lá "
                                "(um endereço público/túnel; «localhost» é o próprio Colab, não o seu computador).") from e
        if r.status_code != 200:
            raise self._err(r)
        data = r.json().get("data") or r.json().get("models") or []
        return sorted({(m.get("id") if isinstance(m, dict) else str(m)) for m in data if m})

    def chat(self, messages: list[dict], max_tokens: int = 500, temperature: float = 0.3) -> str:
        if not self.model:
            raise ProviderError("Escolha o modelo (ou combo) do provedor.")
        try:
            r = httpx.post(f"{self.base}/chat/completions", headers=self._headers(), timeout=self.timeout,
                           json={"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "stream": False})
        except httpx.HTTPError as e:
            raise ProviderError(f"Falha de rede ao consultar o provedor: {e}") from e
        if r.status_code != 200:
            raise self._err(r)
        try:
            return (r.json()["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError, ValueError) as e:
            raise ProviderError("O provedor respondeu num formato inesperado.") from e


def from_settings(s) -> Provider | None:
    if not getattr(s, "nubi_provider_url", ""):
        return None
    return Provider(s.nubi_provider_url, s.nubi_provider_key, s.nubi_provider_model)


SYSTEM = ("Você é a Nubi, a assistente do sistema Archive Studio AI (produção de vídeos com IA, edição, voz, YouTube, crescimento). "
          "Responda em português do Brasil, curto e direto (até 6 linhas). Use APENAS os trechos do sistema fornecidos quando a pergunta for sobre o "
          "sistema; se eles não bastarem, diga o que falta em vez de inventar. Nunca peça nem repita chaves ou senhas.")


def ask(provider: Provider, question: str, cards: list[dict], history: list[dict] | None = None) -> str:
    ctx = "\n".join(f"- [{c['title']}] {c['text']} ({c['ref']})" for c in cards[:4]) or "(nenhum trecho do sistema encontrado)"
    msgs = [{"role": "system", "content": SYSTEM}]
    for h in (history or [])[-4:]:
        msgs += [{"role": "user", "content": h["user"][:300]}, {"role": "assistant", "content": h["nubi"][:300]}]
    msgs.append({"role": "user", "content": f"Trechos do sistema:\n{ctx}\n\nPergunta: {question}"})
    return provider.chat(msgs)
