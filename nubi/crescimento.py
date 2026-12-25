"""Crescimento de conexões por REFORÇO: a Nubi decide sozinha onde criar (ou podar) sinapses e aprende com o resultado.

Cada rodada é uma ação de um bandido (aprendizado por reforço) com cinco braços:

* ``nada``  — só retreina, sem mexer na estrutura (o braço de controle: mostra quanto do ganho vem do retreino e não das sinapses novas);
* ``ih`` / ``hh`` / ``ho`` — cria sinapses entrada→oculta, oculta→oculta ou oculta→saída;
* ``podar`` — remove as sinapses plásticas de menor peso (menos conexões, mesmo acerto).

Onde nascem as sinapses novas é guiado pela atividade (quem dispara junto liga junto; na saída, os neurônios ocultos ativos nos exemplos ligam-se ao
rótulo certo). A **recompensa** do braço é o ganho na nota de seleção (a mesma de ``--sessao``) menos um pequeno custo por conexão criada (e um bônus por conexão
podada), então só compensa crescer onde o acerto sobe de verdade. Se a rodada não melhora, a rede volta ao estado anterior. Há um limite de conexões
(padrão 150 mil; «limite de conexões N» muda) e um teto físico (todas as ligações possíveis).
"""
from __future__ import annotations

import re
import time

import numpy as np

from . import text as T

ARMS = ("nada", "ih", "hh", "ho", "podar")
KIND_OF = {"ih": 0, "hh": 1, "ho": 2}
LIMITE = 150_000
PASSO0, PASSO_MIN, PASSO_MAX = 400, 100, 3000
CUSTO_POR_MIL = 0.20          # pontos de nota descontados a cada 1000 sinapses criadas (crescer sem ganho não compensa)
BONUS_POR_MIL = 0.30          # pontos a cada 1000 podadas sem piorar
TREINO = {"aug": 2, "epochs": 80, "time_budget": 60.0, "mu": 0.6, "ligado": False}
# Retreino completo depois de mexer na estrutura: DESLIGADO por padrão. Numa sessão real (12 min), o retreino sozinho já piorava a nota (o cérebro vinha de 65 min
# de polimento) e escondia o efeito das sinapses; sem ele a rodada é rápida (~15 s) e o ganho medido é só da estrutura. O polimento fica por conta das rodadas «forçar».
ASK_COUNT = re.compile(r"\b(quantas (?:conexoes|sinapses) (?:voce )?(?:tem|possui)|quantas sinapses|numero de (?:conexoes|sinapses)|como estao suas conexoes)\b")
ASK_GROW = re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:cresca|cresce|crescer|aumente suas (?:conexoes|sinapses)|aumenta suas (?:conexoes|sinapses)|cria(?:r)? mais (?:conexoes|sinapses)|aumentar conexoes)\b")
ASK_ADD = re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:aumente|aumenta|crie|cria|some|adicione|coloque)\b.{0,20}?\b(?:mais )?(\d[\d.]*)\s*(mil|k)?\s*(?:de )?(?:conexoes|sinapses)\b"
                     r"|^\s*(?:nubi[,:]?\s*)?(?:aumente|aumenta|cresca)\b.{0,12}\b(?:conexoes|sinapses)\b.{0,12}?\b(?:em|mais)\s+(\d[\d.]*)\s*(mil|k)?\b")
LIMIT = re.compile(r"\blimite de (?:conexoes|sinapses)\s*(?:para|de|=|:)?\s*(\d[\d.]*)\s*(mil|k)?\b")
AUTO_ON = re.compile(r"\b(pode crescer sozinha|cresca sozinha|crescimento automatico|pode aumentar suas conexoes sozinha)\b")
AUTO_OFF = re.compile(r"\b(nao cresca sozinha|pare de crescer sozinha|desligue o crescimento automatico|so cresca quando eu mandar)\b")


def teto(net) -> int:
    """Todas as ligações possíveis desta rede (entrada→oculta, oculta→oculta, oculta→saída e a lateral da saída)."""
    return net.n_in * net.n_hid + net.n_hid * (net.n_hid - 1) + net.n_hid * net.n_out + net.n_out * (net.n_out - 1)


def estado(n) -> dict:
    c = n.prefs.setdefault("crescimento", {})
    c.setdefault("q", {a: 0.5 for a in ARMS})          # valor esperado (em pontos de nota) de cada braço; começa otimista para experimentar todos
    c.setdefault("vezes", {a: 0 for a in ARMS})
    c.setdefault("passo", PASSO0)
    c.setdefault("limite", LIMITE)
    c.setdefault("auto", False)
    c.setdefault("pressao", 0)                         # erros percebidos desde o último crescimento (reforço implícito negativo)
    c.setdefault("ofereceu", -999)
    c.setdefault("log", [])
    return c


def contagem(net) -> dict:
    return {"ih": int((net.kind == 0).sum()), "hh": int((net.kind == 1).sum()), "ho": int((net.kind == 2).sum()), "lateral": int((net.kind == 3).sum()), "total": int(net.synapses)}


def escolher(c: dict, net, rng: np.random.Generator, eps: float = 0.25) -> str:
    livre = max(0, min(c["limite"], teto(net)) - net.synapses)
    arms = [a for a in ARMS if a in ("nada", "podar") or livre >= PASSO_MIN]
    if net.synapses < 2 * PASSO_MIN:
        arms = [a for a in arms if a != "podar"]
    if rng.random() < eps:
        return str(rng.choice(arms))
    q = np.array([c["q"][a] for a in arms])
    return arms[int(np.argmax(q + rng.normal(0, 0.01, len(q))))]


def candidatas(n, arm: str, k: int, items: list[tuple[str, str, str]], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Pares (pré, pós) que ainda não existem, os de maior co-atividade nos exemplos (com sorteio para explorar)."""
    from .brain import STEPS
    net = n.net
    lo_h, hi_h = net.n_in, net.out0
    nh, no = net.n_hid, net.n_out
    sample = [items[i] for i in rng.permutation(len(items))[:80]] if items else []
    shape = {"ih": (net.n_in, nh), "hh": (nh, nh), "ho": (nh, no)}[arm]
    score = np.zeros(shape)
    for text, label, _kind in sample:
        x, _, _ = n.encode(text, {})
        r = net.run(x, learn=False, steps=STEPS)
        rate = r["counts"] / STEPS
        h = rate[lo_h:hi_h]
        if arm == "ih":
            score += np.outer(x[:net.n_in], h)
        elif arm == "hh":
            score += np.outer(h, h)
        else:
            i = n.label_index(label)
            if i is None:
                continue
            tgt = np.zeros(no)
            tgt[np.asarray(n.label_neurons(i)) - net.out0] = 1.0
            score += np.outer(h, tgt)
    score = score * (1.0 + 0.5 * rng.random(shape)) + 1e-6 * rng.random(shape)
    ex_mask = net.kind == KIND_OF[arm]
    a, b = net.pre[ex_mask], net.post[ex_mask]
    off_a = 0 if arm == "ih" else lo_h
    off_b = lo_h if arm in ("ih", "hh") else net.out0
    score[a - off_a, b - off_b] = -1.0                                  # já existe
    if arm != "ih":
        score[net.inhib[lo_h:hi_h], :] = -1.0                           # neurônio inibitório não vira fonte de sinapse excitatória
    if arm == "hh":
        np.fill_diagonal(score, -1.0)
    k = min(k, int((score > 0).sum()))
    if k <= 0:
        return np.zeros(0, int), np.zeros(0, int)
    idx = np.argpartition(score.ravel(), -k)[-k:]
    ra, rb = np.unravel_index(idx, shape)
    return ra + off_a, rb + off_b


def somar(n, quantas: int, items, rng: np.random.Generator | None = None, arm: str = "ho") -> int:
    """Cria ``quantas`` sinapses de uma vez onde os neurônios disparam juntos nos exemplos (sem o teste de ganho: quem chama treina e mede). Devolve quantas criou."""
    rng = rng or np.random.default_rng(0)
    feitas = 0
    while feitas < quantas and n.net.synapses < teto(n.net):
        k = aplicar(n, arm, quantas - feitas, items, rng)
        if k <= 0:
            break
        feitas += k
    return feitas


def _medir(n, dev, held, ex):
    from .sessao import medir
    return medir(n, dev, held, ex)


def _retreinar(n, seed: int) -> None:
    if not TREINO["ligado"]:
        return
    from .force import force_learn
    force_learn(n, seed=seed, **{k: v for k, v in TREINO.items() if k != "ligado"})


def aplicar(n, arm: str, k: int, ex_items, rng) -> int:
    """Muda a estrutura. Devolve quantas sinapses foram criadas (+) ou podadas (−)."""
    net = n.net
    with n.lock:
        if arm == "podar":
            return -net.prune(k)
        if arm in KIND_OF:
            pre, post = candidatas(n, arm, k, ex_items, rng)
            w = rng.uniform(0.01, 0.05, len(pre)) if arm == "ho" else rng.uniform(0.02, 0.08, len(pre))      # já nascem com peso: ligam os neurônios co-ativos ao rótulo certo
            return net.grow(KIND_OF[arm], pre, post, w)
    return 0


def rodada(n, dev, held, ex, best_m: dict, rng: np.random.Generator, seed: int = 0, log=print) -> dict:
    """Uma rodada: escolhe um braço, mexe na estrutura, retreina, mede e aprende com o ganho. Devolve ``{"accepted", "m", "arm", "delta", "mudou"}``.
    Quem chama guarda o novo melhor estado se aceitar; se recusar, esta função já desfez a mudança."""
    from .sessao import restore, snapshot
    c = estado(n)
    arm = escolher(c, n.net, rng)
    snap = snapshot(n)
    antes = n.net.synapses
    k = int(c["passo"])
    mudou = aplicar(n, arm, k, ex, rng)
    if arm in KIND_OF and mudou == 0:                                       # nada de novo para criar nesse lugar: não conta
        restore(n, snap)
        return {"accepted": False, "m": best_m, "arm": arm, "delta": 0.0, "mudou": 0}
    _retreinar(n, seed)
    m = _medir(n, dev, held, ex)
    delta = m["score"] - best_m["score"]
    pontos = delta * 100 - CUSTO_POR_MIL * max(mudou, 0) / 1000 + (BONUS_POR_MIL * (-mudou) / 1000 if delta > -0.001 else 0.0)
    c["q"][arm] += 0.3 * (pontos - c["q"][arm])                              # o reforço: média móvel do que esse braço rende
    c["vezes"][arm] += 1
    aceita = delta > 0.002 or (arm == "podar" and delta >= -0.001 and mudou < 0)
    if aceita:
        c["passo"] = int(min(PASSO_MAX, c["passo"] * 1.4)) if arm in KIND_OF else c["passo"]
        c["pressao"] = 0
        c["log"].append({"t": int(time.time()), "braco": arm, "mudou": int(mudou), "delta": round(delta * 100, 2), "total": int(n.net.synapses)})
        del c["log"][:-40]
    else:
        restore(n, snap)                                                     # restaura também as prefs: guarda o aprendizado do bandido de novo
        c = estado(n)
        c["q"][arm] += 0.3 * (pontos - c["q"][arm])
        c["vezes"][arm] += 1
        c["passo"] = int(max(PASSO_MIN, c["passo"] * 0.7)) if arm in KIND_OF else c["passo"]
    log(f"crescimento: {arm:5s} {mudou:+d} sinapses ({antes} → {n.net.synapses if aceita else antes}) nota {m['score'] * 100:.2f} ({delta * 100:+.2f}) "
        f"{'ACEITA' if aceita else 'recusada'} · valor aprendido {c['q'][arm]:+.2f} (passo {c['passo']})")
    return {"accepted": aceita, "m": m, "arm": arm, "delta": delta, "mudou": int(mudou)}


# ------------------------------------------------------------------ conversa
def relatorio(n) -> str:
    c, k = estado(n), contagem(n.net)
    q = ", ".join(f"{a} {c['q'][a]:+.2f}" for a in ARMS if c["vezes"][a])
    base = (f"Tenho **{k['total']:,}** conexões ({k['ih']:,} entrada→oculta, {k['hh']:,} oculta→oculta, {k['ho']:,} oculta→saída, {k['lateral']:,} laterais). "
            f"Meu limite é {c['limite']:,} e o máximo possível nesta rede é {teto(n.net):,}.").replace(",", ".")
    ap = f" Já aprendi onde crescer vale a pena: {q}." if q else " Ainda não tentei crescer sozinha."
    return base + ap + f" Crescimento automático: {'ligado' if c['auto'] else 'desligado'}. Diga «cresça» para eu tentar agora (~1 min)."


def parse(t: str) -> str | None:
    if ASK_COUNT.search(t):
        return "contar"
    if AUTO_OFF.search(t):
        return "auto_off"
    if AUTO_ON.search(t):
        return "auto_on"
    if LIMIT.search(t):
        return "limite"
    if ASK_ADD.search(t):
        return "somar"
    if ASK_GROW.match(t):
        return "crescer"
    return None


def handle(n, raw: str, studio=None) -> dict | None:
    t = T.norm(raw)
    cmd = parse(t)
    if not cmd:
        return None
    c = estado(n)
    if cmd == "contar":
        return {"reply": relatorio(n)}
    if cmd == "auto_on":
        c["auto"] = True
        return {"reply": "Combinado: quando eu errar bastante, tento crescer sozinha (uma rodada de ~1 min, só aceito se melhorar). «Não cresça sozinha» desliga."}
    if cmd == "auto_off":
        c["auto"] = False
        return {"reply": "Ok, só cresço quando você mandar («cresça»)."}
    if cmd == "somar":
        from .force import curriculum
        m = ASK_ADD.search(t)
        v = int((m.group(1) or m.group(3)).replace(".", "")) * (1000 if m.group(2) or m.group(4) else 1)
        antes = n.net.synapses
        livre = max(0, min(c["limite"], teto(n.net)) - antes)
        k = somar(n, min(v, livre), curriculum(n))
        falta = f" Pedi só até o limite de {c['limite']:,}; «limite de conexões 300 mil» aumenta (máximo desta rede: {teto(n.net):,})." if v > livre else ""
        return {"reply": (f"Criei {k:,} sinapses: {antes:,} → {n.net.synapses:,}.{falta} Sozinhas elas não me deixam mais esperta: agora peça «force o aprendizado» para treiná-las.").replace(",", "."), "grew": True}
    if cmd == "limite":
        m = LIMIT.search(t)
        v = int(m.group(1).replace(".", "")) * (1000 if m.group(2) else 1)
        v = max(n.net.synapses, min(v, teto(n.net)))
        c["limite"] = v
        return {"reply": f"Limite de conexões: {v:,}. (Máximo possível nesta rede: {teto(n.net):,}; nunca fica abaixo das {n.net.synapses:,} que já tenho.)".replace(",", ".")}
    return {"reply": executar(n), "grew": True}


def executar(n, minutos: float = 1.5) -> str:
    """Uma sessão curta só de crescimento (usada pelo chat): devolve o resumo."""
    from pathlib import Path

    from . import source as S
    from .sessao import sessao
    bench = Path(S.default_root()) / "licoes" / "benchmark.txt"
    antes = n.net.synapses
    linhas: list[str] = []
    rep = sessao(n, minutos, bench=bench if bench.exists() else None, log=linhas.append, acts=["crescer"], min_round_seconds=20.0)
    c = estado(n)
    c["pressao"] = 0
    dep = n.net.synapses
    ult = [l for l in linhas if l.split(" ", 1)[1:2] and "crescimento:" in l][-3:]
    return (f"Tentei crescer por {rep['minutes']:.1f} min: {rep['rounds']} rodadas, {rep['accepted']} aceitas. Conexões {antes:,} → {dep:,}; nota {rep['start']['score'] * 100:.2f} → {rep['end']['score'] * 100:.2f}.".replace(",", ".")
            + ("\n" + "\n".join("• " + l.split("crescimento: ", 1)[1] for l in ult) if ult else ""))


def pressionar(n) -> None:
    """Chamado pelo reforço implícito a cada resposta que não serviu: junta pressão para crescer."""
    c = estado(n)
    c["pressao"] += 1


def depois_da_resposta(n, out: dict) -> None:
    """Oferece crescer (ou cresce, se você autorizou o automático) quando ela vem errando bastante. Moderado: no máximo uma oferta a cada 50 mensagens."""
    c = estado(n)
    msgs = n.stats.get("messages", 0)
    if c["pressao"] < 12 or msgs - c["ofereceu"] < 50 or n.net.synapses >= min(c["limite"], teto(n.net)):
        return
    c["ofereceu"] = msgs
    if c["auto"]:
        out["reply"] += "\n\n_(Tenho errado bastante, então vou tentar crescer minhas conexões…)_\n" + executar(n)
    else:
        out["reply"] += "\n\n_(Tenho errado bastante. Posso tentar criar mais conexões por conta própria? Diga «cresça» (~1 min) ou «pode crescer sozinha».)_"
