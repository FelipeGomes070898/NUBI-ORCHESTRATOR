"""Aprendizado por reforço IMPLÍCITO: a Nubi aprende só observando como você reage, sem você dizer «certo» ou «errado».

Sinais que ela lê (sempre comparando a sua mensagem com a decisão anterior dela):

* **Você reformulou o pedido** em poucos instantes («lista meus projetos» → «mostra o que eu tenho»): a resposta anterior não serviu.
  Reforço negativo na decisão antiga e, se agora ela entendeu com segurança, **ensina a frase antiga com o rótulo novo** (a mesma coisa que você
  teria feito com «aprenda: frase => resposta», mas sem você pedir).
* **Você repetiu a mesma frase**: não funcionou. Reforço negativo (sem trocar rótulo).
* **Você seguiu em frente** (assunto diferente) depois de uma resposta segura: recompensa **fraca**, e com teto por rótulo, porque seguir em frente
  é um sinal barato: sem o teto ela poderia reforçar um erro que você só ignorou.

Tudo é anotado em ``prefs["implicito"]`` (os últimos eventos) e você pode perguntar «o que você aprendeu sozinha?». Nada é anunciado a cada mensagem.
"""
from __future__ import annotations

import re
import time

from . import text as T

WINDOW = 120.0            # segundos: depois disso, uma frase parecida já é um assunto novo, não uma reformulação
SIMILAR = 0.34            # Jaccard mínimo das palavras de conteúdo para ser «a mesma coisa dita de outro jeito»
SIMILAR_LOW = 0.25        # se ela quase não tinha entendido a frase antiga, basta uma parecença menor
SAME = 0.85               # acima disso é a mesma frase repetida
WEAK = 0.12               # força da recompensa por «seguir em frente»
CAP, CAP_WINDOW = 5, 200  # no máximo 5 recompensas fracas por rótulo a cada 200 mensagens
KINDS = ("intent", "topic", "custom")
ASK = re.compile(r"\b(o que (voce )?(aprendeu|aprendeste) (sozinha|sozinho|por conta)|aprendeu sozinha|aprendizado implicito|o que voce aprendeu comigo)\b")


def _words(text: str) -> set[str]:
    return {w for w in T.tokens(text) if len(w) > 2}


def similarity(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def _log(n, kind: str, **info) -> None:
    ev = n.prefs.setdefault("implicito", [])
    ev.append({"t": int(time.time()), "tipo": kind, **info})
    del ev[:-40]
    n.stats["implicit_" + kind] = n.stats.get("implicit_" + kind, 0) + 1
    if kind in ("neg", "relabel"):
        from . import crescimento as CR
        CR.pressionar(n)                                                 # respostas que não serviram juntam pressão para crescer


def _apply(n, th: dict, r: float) -> None:
    """Recompensa/punição nas sinapses marcadas pela decisão antiga (traço de elegibilidade guardado)."""
    with n.lock:
        if th.get("elig") is not None:
            n.net.elig = th["elig"].copy()
            n.net.reward(r)


def remember(n, raw: str, out: dict, now: float | None = None) -> None:
    """Guarda a decisão desta mensagem para ler a sua reação na próxima."""
    th = n.last if isinstance(n.last, dict) and n.last.get("text") is not None else None
    if th is None or th.get("text") != raw or th.get("elig") is None or out.get("kind") not in KINDS + ("unknown",) or out.get("label") in ("apps", "corretor", "vendas"):
        n._prev = None
        return
    n._prev = {"th": th, "raw": raw, "label": out.get("label", ""), "kind": out.get("kind", ""), "conf": float(out.get("confidence", 0.0)),
               "t": now if now is not None else time.time(), "unknown": out.get("kind") == "unknown", "idx": n.stats.get("messages", 0)}


def observe(n, raw: str, out: dict, now: float | None = None) -> dict | None:
    """Lê a reação à decisão anterior (``n._prev``) a partir da mensagem atual e da decisão atual. Devolve o evento, se houve aprendizado."""
    prev = getattr(n, "_prev", None)
    n._prev = None
    now = now if now is not None else time.time()
    if not prev or (out.get("learned") and out.get("kind") != "unknown") or out.get("label") == "corretor":
        return None                                                    # você ensinou/avaliou de forma explícita: isso já é reforço de verdade
    sim = similarity(prev["raw"], raw)
    close = now - prev["t"] <= WINDOW
    cur_ok = out.get("kind") in ("intent", "custom") and out.get("confidence", 0.0) >= 0.6
    th = prev["th"]
    if close and sim >= SAME and prev["raw"].strip().lower() == raw.strip().lower():
        _apply(n, th, -0.5)                                            # repetiu igualzinho: a resposta não resolveu
        _log(n, "neg", frase=prev["raw"][:60], rotulo=prev["label"], motivo="repetiu")
        return {"tipo": "neg", "motivo": "repetiu"}
    need = SIMILAR_LOW if (prev["unknown"] or prev["conf"] < 0.35) else SIMILAR
    if close and sim >= need and out.get("label") != prev["label"] and cur_ok and (prev["unknown"] or prev["conf"] < 0.8 or out["confidence"] >= 0.8):
        _apply(n, th, -0.5)                                            # reformulou e agora ela entendeu outra coisa com segurança
        n._forget_nearest(th.get("sig"), prev["label"])
        learned = False
        idx = n.label_index(out["label"])
        if idx is not None and n.labels[idx]["kind"] in ("intent", "custom") and n.has_room(out["label"]):
            n.teach(prev["raw"], out["label"], kind=n.labels[idx]["kind"], passes=2, add_vocab=True)
            learned = True
        _log(n, "relabel" if learned else "neg", frase=prev["raw"][:60], de=prev["label"], para=out["label"], motivo="reformulou")
        return {"tipo": "relabel" if learned else "neg", "motivo": "reformulou", "de": prev["label"], "para": out["label"]}
    if sim < 0.2 and not prev["unknown"] and prev["conf"] >= 0.6 and prev["kind"] in KINDS and prev["label"]:
        caps = n.prefs.setdefault("implicito_caps", {})
        c = caps.get(prev["label"])
        if not c or n.stats.get("messages", 0) - c[1] > CAP_WINDOW:
            c = caps[prev["label"]] = [0, n.stats.get("messages", 0)]
        if c[0] < CAP:
            c[0] += 1
            _apply(n, th, WEAK)                                        # seguiu em frente depois de uma resposta segura: reforço fraquinho e limitado
            n.stats["implicit_pos"] = n.stats.get("implicit_pos", 0) + 1
            return {"tipo": "pos", "motivo": "seguiu em frente", "rotulo": prev["label"]}
    return None


def report(n) -> str:
    ev = n.prefs.get("implicito", [])
    s = n.stats
    head = (f"Aprendi sozinha, só observando você: {s.get('implicit_relabel', 0)} frases reaprendidas depois que você reformulou, "
            f"{s.get('implicit_neg', 0)} respostas que enfraqueci porque não serviram e {s.get('implicit_pos', 0)} reforços fracos por você seguir em frente.")
    if not ev:
        return head + " Ainda não houve nenhum caso marcante."
    lines = []
    for e in ev[-5:]:
        if e["tipo"] == "relabel":
            lines.append(f"• «{e['frase']}» agora significa **{e['para']}** (antes eu achava {e['de'] or 'nada'}).")
        else:
            lines.append(f"• enfraqueci «{e.get('rotulo') or e.get('de') or '?'}» para «{e['frase']}» ({e['motivo']}).")
    return head + "\n" + "\n".join(lines)
