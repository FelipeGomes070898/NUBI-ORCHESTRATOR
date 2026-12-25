"""Aprendizado FORÇADO da Nubi.

O ensino normal mostra cada exemplo algumas vezes e segue em frente; com muita coisa ensinada, um exemplo corrigido pode estragar outro. O
aprendizado forçado faz o contrário: monta um currículo com TUDO que a Nubi já foi ensinada (frases das intenções, respostas que você ensinou,
fatos, cartões estudados) e paráfrases de cada exemplo (palavra a menos, palavras trocadas de lugar, só o começo ou o fim) e PROVA a rede
sem a ajuda da memória de padrões (só os picos decidem). Depois:

* guarda a atividade da camada oculta de cada exemplo (ela não depende da saída) e repete a regra de erro com margem sobre TODOS os exemplos,
  em lotes e por centenas de épocas — o que seria lento apresentando um a um à rede;
* se a conectividade da saída não basta para separar tudo, cresce (sinaptogênese): cria sinapses oculta→saída em etapas, de 20 % até 100 %;
* mede a generalização com paráfrases DIFERENTES das usadas no treino, então não dá para «colar»;
* só mexe nas sinapses dos rótulos de frase/assunto (o humor, aprendido por reforço, não é tocado) e confere o humor no fim.

Só termina quando acerta o alvo, quando esgota as etapas ou o limite de tempo.
"""
from __future__ import annotations

import time

import numpy as np

from . import text as T

KINDS = ("intent", "topic", "custom")
STEPS = 40


# ------------------------------------------------------------------ currículo
def curriculum(n, per_topic: int = 40) -> list[tuple[str, str, str]]:
    """(frase, rótulo, tipo) de tudo que a Nubi deve saber. Junta o que foi ensinado (salvo em disco) com as intenções de fábrica e os cartões."""
    from .actions import INTENTS
    from .source import TOPICS
    seen, out = set(), []

    def add(text, label, kind):
        key = (T.norm(text).strip(), label)
        if text and text.strip() and key not in seen and n.label_index(label) is not None:
            seen.add(key)
            out.append((text.strip(), label, kind))

    for name, (_d, phrases) in INTENTS.items():
        for ph in phrases:
            add(ph, name, "intent")
    for tid, (tname, kw, _p) in TOPICS.items():
        if tid != "memoria":
            for v in (tname, kw, tname + " " + kw):
                add(v, "topic:" + tid, "topic")
    for text, label, kind in getattr(n, "examples", []):
        add(text, label, kind)
    cnt: dict[str, int] = {}
    for c in n.cards:
        if c["kind"] == "fato":
            if c.get("perguntas"):
                add(c["perguntas"][0], "topic:" + c["topic"], "topic")          # uma forma por pergunta: as outras servem à busca e só atrapalhavam as intenções
            else:
                add(c["text"], "topic:" + c["topic"], "topic")
        elif cnt.get(c["topic"], 0) < per_topic:
            cnt[c["topic"]] = cnt.get(c["topic"], 0) + 1
            add(c["title"] + " " + c["text"], "topic:" + c["topic"], "topic")
    return [e for e in out if e[2] in KINDS]


def variants(text: str, rng: np.random.Generator, k: int = 2) -> list[str]:
    """Paráfrases baratas: tira uma palavra, troca duas vizinhas de lugar, ou guarda só o começo/o fim."""
    w = text.split()
    outs: list[str] = []
    if len(w) >= 3:
        for _ in range(k * 3):
            op = int(rng.integers(0, 4))
            x = list(w)
            if op == 0:
                del x[int(rng.integers(0, len(x)))]
            elif op == 1 and len(x) >= 2:
                i = int(rng.integers(0, len(x) - 1))
                x[i], x[i + 1] = x[i + 1], x[i]
            elif op == 2 and len(x) >= 5:
                x = x[: max(3, int(len(x) * 0.7))]
            elif op == 3 and len(x) >= 5:
                x = x[int(len(x) * 0.3):]
            v = " ".join(x)
            if v != text and v not in outs:
                outs.append(v)
            if len(outs) >= k:
                break
    return outs


# ------------------------------------------------------------------ prova (só a rede, sem memória de padrões)
def predict_net(n, text: str) -> tuple[str, float]:
    """Rótulo que a REDE de picos escolhe sozinha (sem a lembrança de padrões) e a margem sobre o segundo colocado."""
    x, _, _ = n.encode(text, {})
    r = n.net.run(x, learn=False, steps=STEPS)
    cand = [i for i, l in enumerate(n.labels) if l["kind"] in KINDS]
    sc = n._scores(r["counts"], cand, r["vmean"])
    order = np.argsort(-sc)
    best = int(order[0])
    second = float(sc[order[1]]) if len(order) > 1 else 0.0
    return n.labels[best]["name"], float(sc[best]) - second


def _evaluate(n, items: list[tuple[str, str, str]]) -> tuple[float, list[tuple[str, str, str, str]]]:
    fails = []
    for text, label, kind in items:
        pred, _m = predict_net(n, text)
        if pred != label:
            fails.append((text, label, kind, pred))
    acc = 1.0 - len(fails) / max(1, len(items))
    return acc, fails


def mood_accuracy(n) -> float:
    """Acerto do humor (aprendido por reforço) nas situações-modelo."""
    from .actions import SENSOR_PATTERNS
    ok = tot = 0
    cand = [i for i, l in enumerate(n.labels) if l["kind"] == "mood"]
    if not cand:
        return 1.0
    for mood, pats in SENSOR_PATTERNS.items():
        for p in pats:
            x, _, _ = n.encode("", p)
            r = n.net.run(x, learn=False, steps=STEPS, rng=np.random.default_rng(1))
            sc = n._scores(r["counts"], cand)
            ok += n.labels[int(np.argmax(sc))]["name"] == mood
            tot += 1
    return ok / max(1, tot)


# ------------------------------------------------------------------ o treino forçado
def _hidden_rates(n, items) -> np.ndarray:
    out = []
    for text, _l, _k in items:
        x, _, _ = n.encode(text, {})
        r = n.net.run(x, learn=False, steps=STEPS)
        out.append(r["counts"][n.net.n_in:n.net.out0] / STEPS)
    return np.array(out)


def force_learn(n, target: float = 0.98, aug: int = 2, seed: int = 0, time_budget: float = 120.0, epochs: int = 120, mu: float = 0.6,
                batch: int = 16, stages: tuple = (0.2, 0.4, 0.6, 0.8, 1.0), u_hi: float = 0.085, u_lo: float = 0.02) -> dict:
    """Treina até acertar. Devolve o relatório (antes/depois, etapas de crescimento, o que ainda erra)."""
    t0 = time.time()
    with n.lock:
        net = n.net
        ex = curriculum(n)
        if len(ex) < 2:
            return {"ok": False, "msg": "Não há nada no currículo ainda. Ensine («aprenda: frase => resposta») ou peça «estude o código»."}
        rng = np.random.default_rng(seed)
        train = list(ex)
        for t, lab, kind in ex:
            train += [(v, lab, kind) for v in variants(t, rng, aug)]
        rt = np.random.default_rng(10_000)                                # paráfrases de PROVA: nunca entram no treino
        seen = {t for t, _l, _k in train}
        test = [(v, lab, kind) for (t, lab, kind) in ex for v in variants(t, rt, 1) if v not in seen]
        mood0 = mood_accuracy(n)
        acc0, _ = _evaluate(n, ex)
        gen0, _ = _evaluate(n, test)
        S, St = _hidden_rates(n, train), _hidden_rates(n, test)
        nh, no = net.n_hid, net.n_out
        # representação densa da saída: linhas = neurônios ocultos, colunas = neurônios de saída
        ho = np.nonzero(net.kind == 2)[0]
        rows, cols = net.pre[ho] - net.n_in, net.post[ho] - net.out0
        W = np.zeros((nh, no)); W[rows, cols] = net.w[ho]
        sg = np.zeros((nh, no)); sg[rows, cols] = net.sign[ho]
        exists = np.zeros((nh, no), bool); exists[rows, cols] = True
        plastic0 = np.zeros((nh, no), bool); plastic0[rows, cols] = net.plastic[ho]
        exc = ~net.inhib[net.n_in:net.out0]
        names = [l["name"] for l in n.labels if l["kind"] in KINDS]
        scope = np.zeros(no, bool)
        lab_cols = {}
        for i, l in enumerate(n.labels):
            c = n.label_neurons(i) - net.out0
            lab_cols[l["name"]] = c
            if l["kind"] in KINDS:
                scope[c] = True
        def target_matrix(items):
            T_ = np.zeros((len(items), no), bool)
            for r, (_t, lab, _k) in enumerate(items):
                T_[r, lab_cols[lab]] = True
            return T_
        Ttr, y_tr, y_te = target_matrix(train), [names.index(l) for _t, l, _k in train], [names.index(l) for _t, l, _k in test]

        def surrogate(Sx, y, Wd, sgd):
            U = Sx @ (Wd * sgd)
            G = np.stack([U[:, lab_cols[nm]].mean(1) for nm in names], 1)
            return float((np.argmax(G, 1) == np.array(y)).mean()) if len(y) else 1.0

        den = (S ** 2).sum(1) + 1e-9
        pl, sgd, Wd = plastic0.copy(), sg.copy(), W.copy()
        wmax = net.p.w_max

        def run_epochs(n_ep: int, wt: np.ndarray, stop_at: float | None) -> None:
            nonlocal Wd
            for ep in range(n_ep):
                perm = np.random.default_rng(seed * 7919 + ep).permutation(len(S))
                for i in range(0, len(S), batch):
                    b = perm[i:i + batch]
                    U = S[b] @ (Wd * sgd)
                    err = np.zeros_like(U)
                    tg = Ttr[b]
                    hi = (u_hi * np.minimum(1.6, 1.0 + 0.15 * (wt[b] - 1.0)))[:, None]      # exemplos difíceis ganham mais peso e mais margem
                    err[tg] = np.broadcast_to(np.maximum(0.0, hi - U), U.shape)[tg]
                    wr = scope[None, :] & ~tg
                    err[wr] = -np.maximum(0.0, U[wr] - u_lo)
                    dW = mu * ((S[b] / den[b][:, None]).T @ (err * wt[b][:, None])) / np.sqrt(len(b))
                    Wd = np.where(pl & scope[None, :], np.clip(Wd + dW, 0.0, wmax), Wd)
                if stop_at is not None and ep % 10 == 9 and surrogate(S, y_tr, Wd, sgd) >= stop_at:
                    break
                if time.time() - t0 > time_budget:
                    break

        def commit() -> int:
            """Escreve na rede: cria as sinapses que faltam e copia os pesos treinados da saída."""
            nonlocal rows, cols
            ho_ = np.nonzero(net.kind == 2)[0]
            have = np.zeros((nh, no), bool)
            have[net.pre[ho_] - net.n_in, net.post[ho_] - net.out0] = True
            add_r, add_c = np.nonzero(exists & ~have)
            g = net.grow_readout(add_r + net.n_in, add_c + net.out0) if len(add_r) else 0
            ho_ = np.nonzero(net.kind == 2)[0]
            rr, cc = net.pre[ho_] - net.n_in, net.post[ho_] - net.out0
            upd = net.plastic[ho_] & scope[cc]
            net.w[ho_[upd]] = Wd[rr[upd], cc[upd]]
            net.w0[ho_[upd]] = net.w[ho_[upd]]                               # a escala sináptica passa a tomar os pesos treinados como referência
            return g

        log, cur_density = [], float(exists[:, scope][exc].mean()) if exc.any() else 1.0
        ones = np.ones(len(S))
        for st, density in enumerate(stages):
            if density > cur_density + 1e-9 and st > 0:                    # etapa de crescimento: sinapses novas (peso 0) nas colunas dos rótulos
                p_add = (density - cur_density) / max(1e-9, 1 - cur_density)
                add = (rng.random((nh, no)) < p_add) & ~exists & exc[:, None] & scope[None, :]
                exists |= add; pl |= add; sgd[add] = 1.0
                cur_density = density
            elif st > 0:
                continue
            run_epochs(epochs, ones, min(0.999, target + 0.015))
            a_s = surrogate(S, y_tr, Wd, sgd)
            log.append({"density": round(cur_density, 2), "train": round(a_s, 3), "paraphrases": round(surrogate(St, y_te, Wd, sgd), 3)})
            if a_s >= target or time.time() - t0 > time_budget:
                break
        grown = commit()
        n.last = None                                                       # as marcas de elegibilidade antigas não valem mais (a rede mudou de tamanho)
        acc, fails = _evaluate(n, ex)
        best = (acc, net.w.copy(), net.w0.copy(), fails)                    # guarda a melhor versão (o polimento pode oscilar)
        pos = {(t, lab): i for i, (t, lab, _k) in enumerate(ex)}            # as linhas 0..len(ex)-1 de S são os exemplos originais
        for rd in range(1, 4):                                              # polimento: a prova real (picos) ainda erra? repete com peso extra nos erros
            if acc >= target or time.time() - t0 > time_budget:
                break
            wt = np.ones(len(S))
            for t, lab, _k, _p in fails:
                wt[pos[(t, lab)]] += 4.0
            run_epochs(30, wt, None)
            grown += commit()
            acc, fails = _evaluate(n, ex)
            log.append({"polish": rd, "real": round(acc, 3)})
            if acc > best[0]:
                best = (acc, net.w.copy(), net.w0.copy(), fails)
        if acc < best[0]:
            acc, fails = best[0], best[3]
            net.w, net.w0 = best[1].copy(), best[2].copy()
        mood1 = mood_accuracy(n)
        mood_repaired = False
        mood0_ok = mood0
        if mood1 < mood0_ok - 0.1:
            from .actions import warmup_mood
            warmup_mood(n, trials=300)
            mood1, mood_repaired = mood_accuracy(n), True
        gen, _ = _evaluate(n, test)
        n.stats["forced"] = n.stats.get("forced", 0) + 1
        n._autosave()
        return {"ok": True, "examples": len(ex), "variants": len(train) - len(ex), "before": round(acc0, 3), "after": round(acc, 3),
                "generalization_before": round(gen0, 3), "generalization_after": round(gen, 3), "synapses_grown": int(grown),
                "synapses": int(net.synapses), "mood_before": round(mood0, 2), "mood_after": round(mood1, 2), "mood_repaired": mood_repaired,
                "seconds": round(time.time() - t0, 1), "stages": log,
                "still_wrong": [{"text": t[:70], "should": lab, "got": pred} for t, lab, _k, pred in fails[:5]]}


def format_report(r: dict) -> str:
    if not r.get("ok"):
        return r.get("msg", "Não consegui forçar o aprendizado agora.")
    pct = lambda x: f"{round(x * 100)} %"  # noqa: E731
    s = (f"⚡ Aprendizado forçado: {r['examples']} exemplos (+{r['variants']} paráfrases de treino), {r['seconds']} s.\n"
         f"• Acerto só com a rede de picos: {pct(r['before'])} → **{pct(r['after'])}**\n"
         f"• Paráfrases que ela nunca viu no treino: {pct(r['generalization_before'])} → **{pct(r['generalization_after'])}**\n"
         f"• Sinapses criadas: {r['synapses_grown']} (total {r['synapses']}) · Humor: {pct(r['mood_before'])} → {pct(r['mood_after'])}" +
         (" (re-treinado)" if r.get("mood_repaired") else ""))
    if r["still_wrong"]:
        s += "\n• Ainda erra: " + "; ".join(f"«{w['text']}» (deveria ser {w['should']}, deu {w['got']})" for w in r["still_wrong"][:3])
    return s
