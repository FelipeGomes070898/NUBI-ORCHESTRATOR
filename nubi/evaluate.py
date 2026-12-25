"""Avaliação e ensino em lote da Nubi: medir quanto ela acerta e ensinar muitas frases de uma vez (um arquivo de texto).

* ``evaluate``: prova a rede de picos sozinha (sem a memória de padrões) em tudo que foi ensinado, em paráfrases que ela nunca viu,
  o humor aprendido por reforço, a decisão completa (rede + memória) e a perplexidade da linguagem neural. É o «boletim» para saber
  se um treino melhorou ou piorou alguma coisa.
* ``teach_file``: lê um arquivo com uma lição por linha:
      frase => resposta            (ela responde isso quando você disser a frase)
      frase -> intenção            (a frase significa uma intenção dela: status, ajuda, saudacao…)
      fato: texto                  (um fato que ela guarda e acha depois)
      # comentário                 (ignorado)
  Depois de uma lição grande vale rodar o aprendizado forçado (``--force``) para a rede acertar tudo.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np

from . import text as T

ARROW = re.compile(r"^\s*(.+?)\s*(=>|->|→)\s*(.+?)\s*$")
FACT = re.compile(r"^\s*(?:fato|fact|saiba que|aprenda que)\s*:?\s+(.+?)\s*$", re.I)


SYN = re.compile(r"^\s*sin[oô]nimos\s*:\s*(.+)$", re.I)
TOPIC = re.compile(r"^\s*assunto\s*:\s*([\w-]+)\s*(?:\|\s*(.+?))?\s*$", re.I)


def parse_benchmark(text: str) -> list[tuple[str, str]]:
    """Arquivo de benchmark: «frase -> rótulo» por linha (``#`` é comentário). Devolve [(frase, rótulo)]."""
    out = []
    for line in text.splitlines():
        line = line.strip().lstrip("\ufeff")
        m = ARROW.match(line) if line and not line.startswith("#") else None
        if m:
            out.append((m.group(1).strip(" \"“”'"), m.group(3).strip()))
    return out


def run_benchmark(n, items: list[tuple[str, str]]) -> dict:
    """Frases que a Nubi nunca viu, com o rótulo certo: acerto só da rede de picos e da decisão completa (rede + memória)."""
    from .force import KINDS, predict_net
    known = {l["name"] for l in n.labels}
    use = [(t, lab) for t, lab in items if lab in known]
    if not use:
        return {"n": 0, "skipped": len(items), "net": None, "full": None, "wrong": []}
    from .actions import min_confidence
    net_ok = full_ok = sure = sure_ok = 0
    wrong = []
    for t, lab in use:
        pred, _m = predict_net(n, t)
        th = n.think(t, kinds=KINDS, record=False)
        full = th["label"]
        net_ok += pred == lab
        full_ok += full == lab
        if th["confidence"] >= min_confidence(th["kind"]) and th["best"] >= 0:          # a conversa agiria (não cairia na busca nem pediria ajuda)
            sure += 1
            sure_ok += full == lab
        if full != lab:
            wrong.append({"text": t[:70], "should": lab, "got": full, "confidence": round(th["confidence"], 2)})
    return {"n": len(use), "skipped": len(items) - len(use), "net": round(net_ok / len(use), 3), "full": round(full_ok / len(use), 3), "wrong": wrong,
            "sure": sure, "sure_ok": sure_ok, "sure_acc": round(sure_ok / sure, 3) if sure else None}


def run_questions(n, items: list[tuple[str, str]]) -> dict:
    """Perguntas novas → a pergunta ensinada que deveria responder. Mede a decisão completa (rede + busca), sem alterar a Nubi."""
    from . import source as S
    from .actions import min_confidence, takes_taught
    ok, answered, errors = 0, 0, []
    last = n.last
    for q, want in items:
        th = n.think(q, kinds=("intent", "topic", "custom"), record=False)
        low = th["confidence"] < min_confidence(th["kind"])
        c, sim = S.match_question(n, q, [th["label"][6:]] if not low and th["label"].startswith("topic:") else None)
        use = c is not None and takes_taught(th, low, sim)
        answered += use
        if use and c["title"] == want:
            ok += 1
        else:
            errors.append((q, want, (c["title"] if use else th["label"] if not low else "não sei"), round(sim, 2)))
    n.last = last
    return {"n": len(items), "ok": ok, "answered": answered, "errors": errors}


def evaluate(n, bench: Path | str | None = None) -> dict:
    """Mede o aprendizado atual. Não altera a rede (``think`` com ``record=False``). ``bench``: arquivo com frases inéditas «frase -> rótulo»."""
    from .force import KINDS, _evaluate, curriculum, mood_accuracy, variants
    t0 = time.time()
    with n.lock:
        ex = curriculum(n)
        rt = np.random.default_rng(10_000)
        seen = {t for t, _l, _k in ex}
        test = [(v, lab, kind) for (t, lab, kind) in ex for v in variants(t, rt, 1) if v not in seen]
        out = {"ok": True, "examples": len(ex), "paraphrases": len(test), "labels": len(n.labels), "cards": len(n.cards), "synapses": int(n.net.synapses)}
        if ex:
            acc, fails = _evaluate(n, ex)
            gen, _g = _evaluate(n, test)
            by_kind: dict[str, list] = {}
            for t, lab, kind in ex:
                by_kind.setdefault(kind, []).append((t, lab, kind))
            full = sum(n.think(t, kinds=KINDS, record=False)["label"] == lab for t, lab, _k in ex) / len(ex)
            out.update(net=round(acc, 3), paraphrase=round(gen, 3), full=round(full, 3),
                       by_kind={k: round(_evaluate(n, v)[0], 3) for k, v in by_kind.items()},
                       wrong=[{"text": t[:70], "should": lab, "got": pred} for t, lab, _k, pred in fails[:8]])
        else:
            out.update(net=None, paraphrase=None, full=None, by_kind={}, wrong=[])
        if bench:
            out["bench"] = run_benchmark(n, parse_benchmark(Path(bench).read_text(encoding="utf-8", errors="replace")))
        out["mood"] = round(mood_accuracy(n), 2)
        out["language"] = dict(n.lm.stats) if n.lm is not None else None
        out["seconds"] = round(time.time() - t0, 1)
    n.stats["evaluated"] = n.stats.get("evaluated", 0) + 1
    n.stats["last_eval"] = {k: out[k] for k in ("net", "paraphrase", "full", "mood", "examples") if k in out}
    return out


def format_eval(r: dict) -> str:
    pct = lambda x: "—" if x is None else f"{round(x * 100)} %"  # noqa: E731
    s = (f"📊 Avaliação: {r['examples']} exemplos ensinados, {r['labels']} rótulos, {r['cards']} trechos, {r['synapses']} sinapses ({r['seconds']} s).\n"
         f"• Acerto só com a rede de picos: **{pct(r['net'])}** · rede + memória de padrões: **{pct(r['full'])}**\n"
         f"• Paráfrases que ela nunca viu ({r['paraphrases']}): **{pct(r['paraphrase'])}** · Humor (reforço): {pct(r['mood'])}")
    if r.get("by_kind"):
        s += "\n• Por tipo: " + ", ".join(f"{k} {pct(v)}" for k, v in sorted(r["by_kind"].items()))
    b = r.get("bench")
    if b:
        s += (f"\n• Benchmark ({b['n']} frases inéditas escritas à mão): só a rede **{pct(b['net'])}** · rede + memória **{pct(b['full'])}**" +
              (f" ({b['skipped']} sem rótulo no cérebro)" if b["skipped"] else ""))
        if b.get("sure"):
            s += (f"\n  Quando ela se arrisca a agir (confiança acima do limiar): **{pct(b['sure_acc'])}** certas ({b['sure_ok']} de {b['sure']}); "
                  f"nas outras {b['n'] - b['sure']} ela busca nos trechos ou diz que não sabe em vez de agir.")
        if b["wrong"]:
            s += "\n  Erra no benchmark: " + "; ".join(f"«{w['text']}» (deveria ser {w['should']}, deu {w['got']})" for w in b["wrong"][:5])
    lm = r.get("language")
    if lm:
        s += f"\n• Linguagem neural: {lm.get('tokens')} palavras, vocabulário {lm.get('vocab')}, perplexidade de treino {lm.get('train_ppl')}, de validação {lm.get('val_ppl')}"
    else:
        s += "\n• Linguagem neural: ainda não treinada (use --lang ou «treine a linguagem»)"
    if r.get("wrong"):
        s += "\n• Ainda erra: " + "; ".join(f"«{w['text']}» (deveria ser {w['should']}, deu {w['got']})" for w in r["wrong"][:4])
    return s


def parse_lessons(text: str) -> list[tuple[str, str, str]]:
    """Linhas do arquivo → (tipo, frase, alvo). Tipos: ``pair`` (frase, resposta/intenção), ``fact`` (fato, '') e ``topic`` (id, nome): as linhas
    depois de «assunto: id | nome» pertencem àquele assunto («assunto: -» volta ao normal)."""
    out = []
    for line in text.splitlines():
        line = line.strip().lstrip("﻿")
        if not line or line.startswith("#"):
            continue
        m = SYN.match(line)
        if m:
            out.append(("syn", m.group(1), ""))
            continue
        m = TOPIC.match(line)
        if m:
            out.append(("topic", m.group(1).lower(), (m.group(2) or "").strip()))
            continue
        m = FACT.match(line)
        if m and (re.match(r"^\s*(?:fato|fact)\s*:", line, re.I) or not ARROW.match(line)):      # «fato: …» é sempre fato, mesmo que cite «=>» ou «->» de exemplo
            out.append(("fact", m.group(1).strip(" ."), ""))
            continue
        m = ARROW.match(line)
        if m:
            out.append(("pair", m.group(1).strip(" \"“”'"), m.group(3).strip(" \"“”'")))
            continue
        out.append(("fact", line.strip(" ."), ""))
    return out


def teach_file(n, path: Path, passes: int = 3) -> dict:
    """Ensina tudo que está no arquivo (uma lição por linha). Devolve o que aprendeu de cada tipo."""
    from .actions import INTENT_ALIASES, _slug
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lessons = parse_lessons(text)
    got = {"ok": True, "lines": len(lessons), "answers": 0, "intents": 0, "variants": 0, "facts": 0, "cards": 0, "topic_cards": 0, "skipped": [], "seconds": 0.0}
    t0 = time.time()
    existing = {l["name"]: l["kind"] for l in n.labels if l["kind"] in ("intent", "custom", "topic")}
    topic = ""
    with n.lock:
        for kind, phrase, target in lessons:
            if kind == "syn":
                got["lines"] -= 1
                group, all_ = [w.strip() for w in phrase.split(",") if w.strip()], n.prefs.setdefault("sinonimos", [])
                if len(group) > 1 and group not in all_:
                    all_[:] = [g for g in all_ if g[0] != group[0]] + [group]          # mesma palavra principal: atualiza o grupo
                continue
            if kind == "topic":
                topic = "" if phrase == "-" else phrase
                got["lines"] -= 1
                if topic:
                    n.prefs.setdefault("assuntos", {})[topic] = target or topic
                continue
            if kind == "fact" and len(T.tokens(phrase)) < 2:
                got["skipped"].append(phrase[:40])
                continue
            if topic and T.norm(target).strip(" .!") not in INTENT_ALIASES and target not in existing:      # dentro de um assunto nada gasta rótulo próprio
                n.store_topic(topic, [q.strip() for q in phrase.split("|") if q.strip()] if kind == "pair" else [], target or phrase)
                got["topic_cards" if kind == "pair" else "facts"] += 1
                continue
            if kind == "fact":
                n.cards.append({"id": f"fato{len(n.cards)}{int(time.time() * 1000)}", "topic": "memoria", "kind": "fato", "title": phrase[:60], "text": phrase, "ref": "ensinado por você"})
                n._learn_vocab(phrase)
                if n.has_room("topic:memoria"):
                    n.teach(phrase, "topic:memoria", kind="topic", desc="O que você me ensinou", passes=passes)
                got["facts"] += 1
                continue
            key = T.norm(target).strip(" .!")
            intent = INTENT_ALIASES.get(key)
            if target in existing:                                            # «frase -> custom:como-exporto-o-cerebro»: mais um jeito de pedir a mesma coisa
                n.teach(phrase, target, kind=existing[target], passes=passes)
                got["intents" if existing[target] == "intent" else "variants"] += 1
            elif intent:
                n.teach(phrase, intent, kind="intent", passes=passes)
                got["intents"] += 1
            elif not n.has_room("custom:" + _slug(phrase)):
                n.store_pair(phrase, target)                                  # sem rótulo livre: vira cartão de texto em vez de derrubar o lote
                got["cards"] += 1
            else:
                n.teach(phrase, "custom:" + _slug(phrase), kind="custom", desc=phrase[:60], response=target, passes=passes)
                n._learn_vocab(phrase)
                got["answers"] += 1
    got["seconds"] = round(time.time() - t0, 1)
    n.stats["taught_files"] = n.stats.get("taught_files", 0) + 1
    n._autosave()
    return got


def format_teach(r: dict) -> str:
    s = f"📚 Lição lida: {r['lines']} linhas → {r['answers']} respostas, {r['intents']} intenções, {r.get('variants', 0)} variações de respostas já ensinadas, {r['facts']} fatos ({r['seconds']} s)."
    if r.get("topic_cards"):
        s += f" {r['topic_cards']} perguntas e respostas entraram em assuntos (não gastam rótulo: a rede aprende o assunto e a busca acha a resposta)."
    if r.get("cards"):
        s += f" {r['cards']} resposta(s) foram para a memória de textos porque os rótulos da rede acabaram (a busca as acha por palavras parecidas)."
    if r["skipped"]:
        s += f" Pulei {len(r['skipped'])} linha(s) curtas demais: " + "; ".join(f"«{x}»" for x in r["skipped"][:3])
    if r["lines"]:
        s += "\nDica: rode o aprendizado forçado (--force ou «force o aprendizado») para a rede acertar tudo isso com folga."
    return s
