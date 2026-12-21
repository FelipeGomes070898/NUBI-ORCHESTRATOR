"""Sessão de treino cronometrada da Nubi.

Roda por um tempo (por exemplo 60 minutos) tentando variações de treino e **só aceita o que melhora** uma nota de seleção; o que piora é
desfeito (volta ao melhor cérebro até ali). Cada rodada faz uma destas ações, com sementes e parâmetros diferentes:

* **forçar**: o aprendizado forçado (``force.py``) com mais ou menos paráfrases, passo e épocas diferentes;
* **humor**: mais tentativas de reforço do humor (recompensa/punição nos sensores);
* **reensinar**: mostra de novo todo o currículo com o ensino normal, em outra ordem;
* **linguagem**: treina a linguagem neural com outro tamanho e guarda se a perplexidade de validação cair.

A **nota de seleção** mistura o acerto da rede de picos sozinha no que foi ensinado, em paráfrases e em frases inéditas escritas à mão
(o conjunto de ajuste, ``--bench``), a decisão completa nelas e o humor. O conjunto **cego** (``--cego``) NUNCA entra nas decisões: só é medido
no começo e no fim, para mostrar se a melhora é de verdade ou se a sessão apenas decorou o conjunto de ajuste.
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np

from . import text as T

NET_KEYS = ("w", "w0", "theta", "pre", "post", "kind", "sign", "plastic", "inhib")


def snapshot(n) -> dict:
    """Foto do estado aprendido (rede, memória, rótulos, linguagem…), para poder desfazer uma rodada que piorou."""
    with n.lock:
        net = n.net
        return {"net": {k: getattr(net, k).copy() for k in NET_KEYS}, "trials": net.trials, "rewards": net.rewards,
                "mem": n.mem.copy(), "mem_lab": list(n.mem_lab), "labels": copy.deepcopy(n.labels), "df": dict(n.df), "n_docs": n.n_docs,
                "cards": list(n.cards), "stats": copy.deepcopy(n.stats), "examples": [list(e) for e in n.examples], "ex_keys": set(n._ex_keys),
                "prefs": copy.deepcopy(n.prefs), "lm": n.lm, "history": list(n.history)}


def restore(n, s: dict) -> None:
    with n.lock:
        for k, v in s["net"].items():
            setattr(n.net, k, v.copy())
        n.net.trials, n.net.rewards = s["trials"], s["rewards"]
        n.net.reset_state()
        n.mem, n.mem_lab = s["mem"].copy(), list(s["mem_lab"])
        n.labels, n.df, n.n_docs = copy.deepcopy(s["labels"]), dict(s["df"]), s["n_docs"]
        n.cards, n.stats, n.examples = list(s["cards"]), copy.deepcopy(s["stats"]), [list(e) for e in s["examples"]]
        n._ex_keys, n.prefs, n.lm, n.history = set(s["ex_keys"]), copy.deepcopy(s["prefs"]), s["lm"], list(s["history"])
        n.last = n.pending = None


def _bench_items(n, path) -> list[tuple[str, str]]:
    from .evaluate import parse_benchmark
    if not path:
        return []
    known = {l["name"] for l in n.labels}
    return [(t, lab) for t, lab in parse_benchmark(Path(path).read_text(encoding="utf-8", errors="replace")) if lab in known]


def medir(n, dev: list[tuple[str, str]], held: list[tuple[str, str, str]], ex: list[tuple[str, str, str]]) -> dict:
    """Nota de seleção e os números que a compõem. Não altera a rede."""
    from .force import KINDS, _evaluate, mood_accuracy, predict_net
    with n.lock:
        cur, _f = _evaluate(n, ex)
        para, _p = _evaluate(n, held) if held else (cur, [])
        mood = mood_accuracy(n)
        d_net = d_full = None
        if dev:
            d_net = sum(predict_net(n, t)[0] == lab for t, lab in dev) / len(dev)
            d_full = sum(n.think(t, kinds=KINDS, record=False)["label"] == lab for t, lab in dev) / len(dev)
    parts = {"cur": cur, "para": para, "mood": mood, "dev_net": d_net, "dev_full": d_full}
    w = {"cur": 0.20, "para": 0.15, "mood": 0.10, "dev_net": 0.25, "dev_full": 0.30}
    use = {k: v for k, v in parts.items() if v is not None}
    parts["score"] = sum(w[k] * v for k, v in use.items()) / sum(w[k] for k in use)
    return parts


def _fmt(m: dict) -> str:
    f = lambda x: "—" if x is None else f"{x * 100:.0f}"  # noqa: E731
    return f"nota {m['score'] * 100:.2f} (ensinado {f(m['cur'])}, paráfrases {f(m['para'])}, ajuste só-rede {f(m['dev_net'])}/completo {f(m['dev_full'])}, humor {f(m['mood'])})"


def sessao(n, minutes: float = 60.0, bench=None, cego=None, corpus=None, log=print, seed: int = 0, min_round_seconds: float = 60.0, acts: list[str] | None = None) -> dict:
    """Roda a sessão de treino por ``minutes`` minutos. Devolve o relatório (antes/depois, rodadas aceitas e recusadas)."""
    from .actions import warmup_mood
    from .force import curriculum, force_learn, variants
    from .lang import NeuralLM
    t0 = time.time()
    deadline = t0 + minutes * 60.0
    rng = np.random.default_rng(seed)
    stamp = lambda: f"[{int(time.time() - t0) // 60:02d}:{int(time.time() - t0) % 60:02d}]"  # noqa: E731
    dev = _bench_items(n, bench)
    blind = _bench_items(n, cego)
    if corpus:
        extra = []
        src = Path(corpus)
        for f in ([src] if src.is_file() else sorted(list(src.rglob("*.txt")) + list(src.rglob("*.md")))):
            extra.append(f.read_text(encoding="utf-8", errors="replace"))
        n.corpus_extra = extra
    ex = curriculum(n)
    rt = np.random.default_rng(777)
    seen = {t for t, _l, _k in ex}
    held = [(v, lab, kind) for (t, lab, kind) in ex for v in variants(t, rt, 1) if v not in seen]

    def blind_report(tag: str) -> dict | None:
        if not blind:
            return None
        from .evaluate import run_benchmark
        r = run_benchmark(n, blind)
        sure = "—" if r["sure_acc"] is None else f"{r['sure_acc'] * 100:.0f} %"
        log(f"{stamp()} CEGO ({tag}): {r['n']} frases inéditas · só a rede {r['net'] * 100:.0f} % · rede + memória {r['full'] * 100:.0f} % · quando age {sure} ({r['sure_ok']}/{r['sure']})")
        return r

    log(f"{stamp()} Sessão de {minutes:g} min · currículo {len(ex)} exemplos, {len(held)} paráfrases de seleção, {len(dev)} frases de ajuste, {len(blind)} cegas")
    start_m = medir(n, dev, held, ex)
    log(f"{stamp()} ponto de partida: {_fmt(start_m)}")
    blind0 = blind_report("antes")
    best_m, best_s = start_m, snapshot(n)
    lm_best = (n.lm.stats.get("val_ppl") if n.lm is not None else None)
    acts = list(acts) if acts else ["forçar", "linguagem", "crescer"]          # «humor» e «reensinar» foram sempre rejeitados na sessão de 65 min (só gastavam tempo); o código deles segue abaixo para quem quiser reativar
    rounds, accepted = [], 0
    k = 0
    while deadline - time.time() >= min_round_seconds:
        act = acts[k % len(acts)]
        k += 1
        s = int(rng.integers(1, 10_000))
        t_r = time.time()
        remaining = deadline - time.time()
        try:
            if act == "forçar":
                aug, mu, ep = int(rng.choice([2, 3, 4])), float(rng.choice([0.4, 0.6, 0.8])), int(rng.choice([80, 120, 160]))
                desc = f"forçar aug={aug} mu={mu} épocas={ep} semente={s}"
                force_learn(n, seed=s, aug=aug, mu=mu, epochs=ep, time_budget=min(240.0, remaining))
            elif act == "crescer":
                from . import crescimento as CR
                res = CR.rodada(n, dev, held, ex, best_m, rng, seed=s, log=lambda m: log(f"{stamp()} rodada {k:02d} {m}"))
                if res["accepted"]:
                    best_m, best_s = res["m"], snapshot(n)
                    n._autosave() if n.autosave else n.save()
                    accepted += 1
                rounds.append({"round": k, "action": act, "desc": f"crescer {res['arm']} {res['mudou']:+d}", "accepted": res["accepted"], "score": round(res["m"]["score"], 4)})
                if not res["accepted"]:
                    best_s = snapshot(n)                                    # a rodada recusada já desfez a estrutura mas guardou o que o bandido aprendeu
                continue
            elif act == "humor":
                tr, neg = int(rng.choice([200, 400, 600])), float(rng.choice([0.7, 1.0]))
                desc = f"humor tentativas={tr} punição={neg} semente={s}"
                warmup_mood(n, trials=tr, seed=s, neg=neg)
            elif act == "reensinar":
                mu = float(rng.choice([0.4, 0.6, 0.9]))
                desc = f"reensinar mu={mu} semente={s}"
                order = np.random.default_rng(s).permutation(len(ex))
                end = time.time() + min(240.0, remaining)
                for i in order:
                    if time.time() > end:
                        break
                    t, lab, kind = ex[int(i)]
                    n.teach(t, lab, kind=kind, passes=2, add_vocab=False, mu=mu, record=False)
            else:
                emb, hid, lr = int(rng.choice([24, 32, 48])), int(rng.choice([64, 96, 128])), float(rng.choice([0.005, 0.01, 0.02]))
                desc = f"linguagem emb={emb} oculta={hid} lr={lr}"
                lm = NeuralLM(emb=emb, hid=hid, seed=s)
                r = lm.train(n.corpus(), epochs=60, lr=lr, time_budget=min(90.0, remaining))
                v = r.get("val_ppl") if r.get("ok") else None
                if v is not None and (lm_best is None or v < lm_best):
                    log(f"{stamp()} rodada {k:02d} {desc}: perplexidade de validação {lm_best} → {v}: ACEITA")
                    n.lm, lm_best = lm, v
                    n.stats["language_trained"] = n.stats.get("language_trained", 0) + 1
                    best_s = snapshot(n)
                    n._autosave()
                    accepted += 1
                    rounds.append({"round": k, "action": act, "desc": desc, "accepted": True, "val_ppl": v})
                else:
                    log(f"{stamp()} rodada {k:02d} {desc}: perplexidade de validação {v} (melhor {lm_best}): recusada")
                    rounds.append({"round": k, "action": act, "desc": desc, "accepted": False, "val_ppl": v})
                continue
        except Exception as e:  # noqa: BLE001 - uma rodada com erro não derruba a sessão: desfaz e segue
            log(f"{stamp()} rodada {k:02d} {act}: erro «{e}» — desfeita")
            restore(n, best_s)
            continue
        m = medir(n, dev, held, ex)
        gain = m["score"] - best_m["score"]
        if gain > 0.002:
            best_m, best_s = m, snapshot(n)
            n._autosave() if n.autosave else n.save()
            accepted += 1
            log(f"{stamp()} rodada {k:02d} {desc} ({time.time() - t_r:.0f}s): {_fmt(m)} · {gain * 100:+.2f}: ACEITA")
            rounds.append({"round": k, "action": act, "desc": desc, "accepted": True, "score": round(m["score"], 4)})
        else:
            restore(n, best_s)
            log(f"{stamp()} rodada {k:02d} {desc} ({time.time() - t_r:.0f}s): nota {m['score'] * 100:.2f} ({gain * 100:+.2f}): recusada, volta ao melhor")
            rounds.append({"round": k, "action": act, "desc": desc, "accepted": False, "score": round(m["score"], 4)})
    restore(n, best_s)
    n.stats["sessions"] = n.stats.get("sessions", 0) + 1
    n.save()
    end_m = medir(n, dev, held, ex)
    log(f"{stamp()} fim: {_fmt(end_m)}")
    blind1 = blind_report("depois")
    rep = {"ok": True, "minutes": round((time.time() - t0) / 60, 1), "rounds": len(rounds), "accepted": accepted, "start": start_m, "end": end_m, "blind_before": blind0,
           "blind_after": blind1, "history": rounds}
    log(f"{stamp()} {len(rounds)} rodadas, {accepted} aceitas, nota {start_m['score'] * 100:.2f} → {end_m['score'] * 100:.2f}, {rep['minutes']} min")
    return rep
