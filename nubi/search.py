"""A Nubi aprende a PESQUISAR vídeos virais no YouTube (pela API oficial, veja ``youtube/discover.py``).

O que ela aprende, e como:
* **seus critérios** — «2 semanas», «mais de 1 milhão de visualizações», «em inglês», «sem Shorts»…: cada pedido atualiza os critérios padrão dela;
* **seus gostos** — 👍/👎 (ou «gostei do 2» / «não gostei do 3») num resultado ensina palavras do título e canais que você aprova ou rejeita; os próximos
  resultados são reordenados por isso e as próximas buscas usam essas palavras;
* **quais jeitos de pesquisar dão certo** — cada «estratégia» (o tema que você pediu, os seus interesses aprendidos, fórmulas de explicação como
  «why/how/explained», os canais que você curtiu) tem um valor que sobe com 👍 e cai com 👎 (aprendizado por reforço simples, tipo bandido de vários braços);
  a Nubi usa a melhor e, de vez em quando, testa outra.
Tudo fica salvo junto da memória dela. Não é a rede de picos que guarda isso: é uma memória de preferências atualizada por recompensa.
"""
from __future__ import annotations

import random
import re
import time
from datetime import datetime, timezone

from ._compat import Criteria
from . import text as T

STRATEGIES = ("tema", "interesses", "explicacao", "canais")
SEEDS = ["why", "how", "explained", "secret", "hidden truth", "impossible", "what really happens"]
STOP_Q = set("""pesquise pesquisa pesquisar procure procurar ache achar encontre busque buscar mostre mostrar um uma uns umas video videos vídeo vídeos viral virais virou
youtube novo nova novos novas recente recentes postado postados publicado publicados com mais de acima que seja e esteja estejam sobre para me quero queria tipo
visualizacoes visualizações views milhao milhão milhoes milhões mil dias semanas semana mes mês ultimas últimas ultimos últimos find search show look for a an the
videos with over than more new recent posted published about on in of that is are viral""".split())


def _num(s: str) -> float:
    return float(s.replace(",", "."))


def parse_request(text: str) -> tuple[dict, str]:
    """Critérios e tema de um pedido em linguagem natural (PT/EN). Devolve (critérios encontrados, tema)."""
    t = T.norm(text)
    c: dict = {}
    m = re.search(r"(\d+)\s*(dia|dias|day|days|semana|semanas|week|weeks|mes|meses|month|months)", t)
    if m:
        n, u = int(m.group(1)), m.group(2)
        c["days"] = n * (1 if u.startswith(("dia", "day")) else 7 if u.startswith(("sem", "week")) else 30)
    elif re.search(r"ultima semana|esta semana|essa semana|this week|past week|last week", t):
        c["days"] = 7
    elif re.search(r"\bhoje\b|today|ultimas 24|last 24", t):
        c["days"] = 1
    elif re.search(r"esse mes|este mes|ultimo mes|this month|last month", t):
        c["days"] = 30
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(milhoes|milhao|million|mi\b|m\b|mil\b|k\b|thousand)", t)
    if m:
        n, u = _num(m.group(1)), m.group(2)
        c["min_views"] = int(n * (1_000_000 if u.startswith(("milh", "million", "mi", "m")) and not u.startswith("mil\b") and u not in ("mil",) else 1000))
    if re.search(r"em ingles|in english|english", t):
        c["language"] = "en"
    elif re.search(r"em portugues|in portuguese|portugues", t):
        c["language"] = "pt"
    elif re.search(r"em espanhol|in spanish|espanhol", t):
        c["language"] = "es"
    if re.search(r"sem shorts|no shorts|exceto shorts|longo|long video|video longo", t):
        c["exclude_shorts"] = True
    m = re.search(r"\b(?:sobre|about)\s+(.+)$", text.strip(), flags=re.I) or \
        re.search(r"\b(?:de|do|da|on)\s+(?!um\b|uma\b|video|vídeo|\d|visualiza|views|milh|mil\b|ate\b|até\b)(.+)$", text.strip(), flags=re.I)
    topic = ""
    if m:
        cand = m.group(1)
        cand = re.split(r"\b(?:que|com|postad|publicad|acima|mais de|recente|with|posted|over|from the last)\b", cand, flags=re.I)[0]
        topic = " ".join(w for w in re.findall(r"[\wÀ-ÿ'-]+", cand) if T.norm(w) not in STOP_Q)[:60]
    return c, topic


def _split_topics(text: str) -> list[str]:
    parts = re.split(r"[,;/\n]|\be\b|\band\b|\bsobre\b|\bde\b", text or "")
    return [" ".join(p.split()) for p in parts if len(" ".join(p.split())) >= 4]


def channel_brief(ch) -> dict:
    """Resumo do que o canal precisa (nicho, público, estilo de título, o que evitar, formato) para orientar a pesquisa. ``ch`` é um Channel ou dict."""
    g = (lambda k, d="": (ch.get(k, d) if isinstance(ch, dict) else getattr(ch, k, d)) or d)
    kw: dict[str, float] = {}
    for src, w in ((g("niche"), 3.0), (g("audience"), 1.5), (g("title_style_notes"), 1.0), (" ".join(g("title_formulas", [])), 0.8), (" ".join(g("recent_titles", [])[:20]), 0.6), (g("name"), 0.5)):
        for t in T.tokens(str(src)):
            if len(t) >= 4:
                kw[t] = kw.get(t, 0.0) + w
    ordered = [w for w, _ in sorted(kw.items(), key=lambda kv: -kv[1])][:30]
    return {"id": g("id"), "name": g("name"), "language": (g("language", "pt-BR") or "pt-BR").split("-")[0].lower(), "keywords": ordered,
            "topics": _split_topics(g("niche"))[:6], "forbidden": [T.norm(x).strip() for x in re.split(r"[,;\n]", g("forbidden")) if len(x.strip()) >= 3],
            "recent": [str(x) for x in g("recent_titles", [])[:30]], "long": int(g("duration_s", 480) or 480) > 180, "audience": g("audience"), "niche": g("niche")}


def relevance(v: dict, brief: dict) -> tuple[float, list[str]]:
    toks = set(_tok(v["title"] + " " + " ".join(v.get("tags") or []) + " " + v.get("channel", "")))
    hit = [k for k in brief["keywords"] if k in toks]
    return round(min(1.0, len(hit) / 3.0), 2), hit[:6]


def is_blocked(v: dict, brief: dict) -> bool:
    t = T.norm(v["title"] + " " + " ".join(v.get("tags") or []))
    return any(f in t for f in brief["forbidden"])


def overlaps_recent(v: dict, brief: dict) -> bool:
    from ._compat import similarity
    return any(similarity(v["title"], r) >= 0.55 for r in brief["recent"])


def _tok(title: str) -> list[str]:
    return [w for w in T.tokens(title) if len(w) >= 4 and not w.isdigit()]


class SearchSkill:
    def __init__(self, store: dict, channel_id: str = ""):
        """``channel_id``: cada canal tem a sua própria memória de gostos, critérios e estratégias (o que serve a um canal não serve a outro)."""
        s = store.setdefault("search_ch", {}).setdefault(channel_id, {}) if channel_id else store.setdefault("search", {})
        self.channel_id = channel_id
        s.setdefault("criteria", Criteria().to_dict())
        s.setdefault("interests", {})
        s.setdefault("avoid", {})
        s.setdefault("channels", {})
        s.setdefault("strategies", {k: {"q": 0.0, "n": 0} for k in STRATEGIES})
        s.setdefault("runs", 0)
        s.setdefault("quota", {"day": "", "used": 0})
        s.setdefault("last", [])
        self.s = s
        for k in STRATEGIES:
            s["strategies"].setdefault(k, {"q": 0.0, "n": 0})

    # ------------------------------------------------------------------ critérios (o jeito que VOCÊ pesquisa)
    def criteria(self, overrides: dict | None = None) -> Criteria:
        d = {**self.s["criteria"], **{k: v for k, v in (overrides or {}).items() if v not in (None, "")}}
        return Criteria(**{k: d[k] for k in Criteria().to_dict() if k in d})

    def remember(self, found: dict) -> None:
        self.s["criteria"].update({k: v for k, v in found.items() if k in Criteria().to_dict()})

    # ------------------------------------------------------------------ quais buscas fazer
    def top_interests(self, k: int = 3) -> list[str]:
        return [w for w, v in sorted(self.s["interests"].items(), key=lambda kv: -kv[1]) if v > 0.3][:k]

    def plan(self, topic: str = "", niche: str = "", n: int = 2, epsilon: float = 0.2, rng: random.Random | None = None,
             brief: dict | None = None) -> list[tuple[str, str]]:
        """Escolhe até ``n`` buscas: a estratégia de maior valor + (às vezes) uma estratégia sorteada para continuar explorando.
        Com ``brief`` (o perfil do canal), os temas do nicho do canal viram as buscas quando você não pede um tema."""
        rng = rng or random.Random()
        cands: dict[str, str] = {}
        ctopics = (brief or {}).get("topics") or []
        if not topic and ctopics:
            runs = self.s["runs"]
            topic = ctopics[runs % len(ctopics)]                       # reveza os temas do nicho a cada pesquisa
            niche = niche or ctopics[0]
        if topic:
            cands["tema"] = topic
        ints = self.top_interests()
        if ints:
            cands["interesses"] = " ".join(ints)
        base = niche or topic or (ints[0] if ints else "")
        cands["explicacao"] = f"{rng.choice(SEEDS)} {base}".strip()
        liked = [c for c, v in sorted(self.s["channels"].items(), key=lambda kv: -kv[1]["w"]) if kv_ok(v)]
        if liked:
            cands["canais"] = self.s["channels"][liked[0]]["name"]
        order = sorted(cands, key=lambda k: -(self.s["strategies"][k]["q"] + (0.5 if k == "tema" else 0.0)))
        picks = order[:max(1, n - 1)]
        rest = [k for k in order if k not in picks]
        if rest and (rng.random() < epsilon or len(picks) < n):
            picks.append(rng.choice(rest))
        return [(k, cands[k]) for k in picks[:n]]

    # ------------------------------------------------------------------ ordenar pelo gosto aprendido
    def preference(self, v: dict) -> float:
        toks = set(_tok(v["title"]))
        like = sum(self.s["interests"].get(w, 0.0) for w in toks)
        dislike = sum(self.s["avoid"].get(w, 0.0) for w in toks)
        ch = self.s["channels"].get(v["channel_id"])
        return like - dislike + (ch["w"] if ch else 0.0)

    def rank(self, results: list[dict], brief: dict | None = None) -> list[dict]:
        """Ordena por nota de viralização + o seu gosto aprendido + o encaixe com o canal (nicho, público, estilo de título)."""
        out = []
        for v in results:
            v["preference"] = round(self.preference(v), 2)
            if brief:
                if is_blocked(v, brief):
                    continue                                          # assunto que o canal pediu para evitar
                v["fit"], v["fit_words"] = relevance(v, brief)
                v["similar_to_yours"] = overlaps_recent(v, brief)
            out.append(v)
        return sorted(out, key=lambda v: -(v["score"] + 8 * max(-3, min(3, v["preference"])) + (25 * v.get("fit", 0.0) - (15 if v.get("similar_to_yours") else 0))))

    # ------------------------------------------------------------------ aprender com o seu 👍/👎
    def feedback(self, video: dict, good: bool) -> dict:
        r = 1.0 if good else -1.0
        bucket, other = ("interests", "avoid") if good else ("avoid", "interests")
        for w in set(_tok(video["title"])):
            self.s[bucket][w] = round(self.s[bucket].get(w, 0.0) + 0.5, 2)
            if self.s[other].get(w):
                self.s[other][w] = round(max(0.0, self.s[other][w] - 0.25), 2)
        cid = video.get("channel_id")
        if cid:
            ch = self.s["channels"].setdefault(cid, {"name": video.get("channel", ""), "w": 0.0})
            ch["w"] = round(max(-2.0, min(3.0, ch["w"] + 0.8 * r)), 2)
        strat = video.get("strategy")
        if strat in self.s["strategies"]:
            st = self.s["strategies"][strat]
            st["q"] = round(st["q"] + 0.3 * (r - st["q"]), 3)                 # média móvel da recompensa
            st["n"] += 1
        return {"strategy": strat, "q": self.s["strategies"].get(strat, {}).get("q"), "interesses": self.top_interests(5)}

    # ------------------------------------------------------------------ cota diária estimada
    def charge(self, units: int) -> int:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        q = self.s["quota"]
        if q["day"] != today:
            q.update(day=today, used=0)
        q["used"] += units
        return q["used"]

    def snapshot(self) -> dict:
        return {"criteria": self.s["criteria"], "interests": self.top_interests(8), "avoid": [w for w, v in sorted(self.s["avoid"].items(), key=lambda kv: -kv[1])[:6]],
                "channels": [{"id": k, **v} for k, v in sorted(self.s["channels"].items(), key=lambda kv: -kv[1]["w"])[:6]],
                "strategies": self.s["strategies"], "runs": self.s["runs"], "quota": self.s["quota"]}


def kv_ok(v: dict) -> bool:
    return v.get("w", 0) > 0.5
