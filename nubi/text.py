"""Texto → picos: o que a Nubi lê vira intensidades nos neurônios de entrada (codificação por taxa de disparo)."""
from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter

# Obs.: «você/voce/vc» NÃO são palavras vazias aqui: «me fale sobre você» e «fale sobre redes» são pedidos diferentes (nos testes com frases
# inéditas, manter o pronome melhorou a decisão nas três sementes de rede experimentadas).
STOP = set("""a o as os um uma uns umas de do da dos das em no na nos nas por para com sem sob sobre entre e ou que se ao aos à às pelo pela
pelos pelas como mais mas já não nao é são foi ser tem ter há the of and in on at to for with by from is are was it its this that an be you your
eu me meu minha pra pro isso isto esse essa esses essas aquele aquela ele ela eles elas nós seu sua""".split())

SENSORS = ["TYPING", "WORK", "WEB", "NOVELTY", "SILENCE", "SOCIAL", "ERROR", "SUCCESS"]


def norm(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")


def tokens(text: str, keep_stop: bool = False) -> list[str]:
    """Palavras normalizadas (sem acento), com identificadores como `step_miniaturas` e `camelCase` quebrados em partes."""
    t = re.sub(r"([a-z])([A-Z])", r"\1 \2", text or "")
    out = []
    for w in re.findall(r"[a-z0-9]+", norm(t)):
        if len(w) < 2 or (not keep_stop and w in STOP):
            continue
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


STEM = 4


def features(text: str) -> Counter:
    """Unigramas, bigramas (a ordem importa um pouco) e radicais (``p:trei`` para treine/treino/treinar) de uma frase.

    O radical deixa a rede reconhecer a mesma ideia em outra flexão do verbo, sem ter visto aquela palavra exata: nos testes com frases
    inéditas ele melhorou o acerto nas três sementes de rede experimentadas."""
    tk = tokens(text)
    c = Counter(tk)
    for a, b in zip(tk, tk[1:]):
        c[a + "_" + b] += 1
    for w in tk:
        if len(w) > STEM:
            c["p:" + w[:STEM]] += 1
    return c


def _h(s: str, salt: int) -> int:
    return int(hashlib.blake2b(f"{salt}|{s}".encode(), digest_size=4).hexdigest(), 16)


def encode(text: str, n_text: int, idf: dict[str, float] | None = None, max_features: int = 16, fan: int | None = None):
    """Devolve (taxas dos ``n_text`` neurônios de entrada de texto, nº de palavras novas, nº de palavras). Cada característica ativa ``fan``
    neurônios (hash); as mais raras (idf alto) têm intensidade maior; no máximo ``max_features`` características por frase."""
    feats = features(text)
    idf = idf or {}
    scored = sorted(((cnt * (1.0 + idf.get(f, 2.0)), f) for f, cnt in feats.items()), reverse=True)[:max_features]
    rates = [0.0] * n_text
    if not scored:
        return rates, 0, 0
    top = scored[0][0]
    if fan is None:                                           # poucas características → cada uma ocupa mais neurônios (a entrada total fica parecida)
        fan = int(min(8, max(2, round(16 / len(scored)))))
    for sc, f in scored:
        val = 0.45 + 0.55 * (sc / top)
        for k in range(fan):
            i = _h(f, k) % n_text
            rates[i] = max(rates[i], val)
    uni = [f for f in feats if "_" not in f]
    new = sum(1 for f in uni if f not in idf)
    return rates, new, len(uni)


def idf_of(df: dict[str, int], n_docs: int) -> dict[str, float]:
    return {f: math.log((1 + n_docs) / (1 + d)) + 0.5 for f, d in df.items()}
