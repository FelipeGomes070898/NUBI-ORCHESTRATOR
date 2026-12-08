"""Linguagem neural da Nubi: um pequeno modelo de linguagem em palavras, treinado só com numpy (CPU).

Arquitetura (estilo «modelo de linguagem neural probabilístico»): as ``CTX`` palavras anteriores viram vetores (embeddings), são concatenadas,
passam por uma camada oculta tanh e uma softmax dá a probabilidade da próxima palavra. Na geração, essa probabilidade é misturada com a de
um n-grama (trigrama com recuo) contado no mesmo texto: a rede dá generalização, o n-grama dá fluência local.

Honestidade: o corpus é pequeno (o que a Nubi estudou e o que você ensinou), então o modelo escreve frases parecidas com esse material,
não textos novos e corretos como um LLM. Serve para falar sobre o que ela conhece, continuar frases e dar uma «tentativa neural» quando
a busca nos cartões não acha nada.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

CTX = 3
BOS, EOS, UNK = "<s>", "</s>", "<unk>"
_TOK = re.compile(r"[\wÀ-ÿ'-]+|[.,;:!?]")
_END = {".", "!", "?"}


def tokenize(text: str) -> list[str]:
    text = re.sub(r"⟨[^⟩]*⟩|`|\*\*|\*|_\(|\)_|«|»|•|\[[^\]]*\]|https?://\S+", " ", text or "")
    return [w.lower() for w in _TOK.findall(text)]


def detok(words: list[str]) -> str:
    out = ""
    for w in words:
        if w in _END or w in {",", ";", ":"}:
            out = out.rstrip() + w + " "
        else:
            out += w + " "
    s = out.strip()
    return (s[:1].upper() + s[1:]) if s else s


def sentences(text: str) -> list[list[str]]:
    """Quebra um texto em frases já tokenizadas (cada uma termina em ponto/!/? ou no fim do trecho)."""
    out, cur = [], []
    for w in tokenize(text):
        cur.append(w)
        if w in _END:
            out.append(cur)
            cur = []
    if len(cur) >= 3:
        out.append(cur)
    return [s for s in out if len(s) >= 3]


class NeuralLM:
    def __init__(self, emb: int = 32, hid: int = 96, seed: int = 3):
        self.emb, self.hid, self.seed = emb, hid, seed
        self.vocab: list[str] = [BOS, EOS, UNK]
        self.idx = {w: i for i, w in enumerate(self.vocab)}
        self.params: dict[str, np.ndarray] = {}
        self.ngram: dict[tuple, Counter] = {}
        self.bigram: dict[tuple, Counter] = {}
        self.unigram: Counter = Counter()
        self.stats = {"tokens": 0, "epochs": 0, "loss": None, "val_ppl": None, "train_ppl": None}

    # ------------------------------------------------------------------ dados
    @property
    def V(self) -> int:
        return len(self.vocab)

    def _build_vocab(self, sents: list[list[str]], max_vocab: int = 4000) -> None:
        c = Counter(w for s in sents for w in s)
        keep = [w for w, _ in c.most_common(max_vocab - 3)]
        self.vocab = [BOS, EOS, UNK] + keep
        self.idx = {w: i for i, w in enumerate(self.vocab)}

    def _ids(self, s: list[str]) -> list[int]:
        return [self.idx.get(w, 2) for w in s]

    def _samples(self, sents: list[list[str]]) -> tuple[np.ndarray, np.ndarray]:
        X, Y = [], []
        for s in sents:
            ids = [0] * CTX + self._ids(s) + [1]
            for i in range(CTX, len(ids)):
                X.append(ids[i - CTX:i])
                Y.append(ids[i])
        return np.array(X, np.int32), np.array(Y, np.int32)

    def _count_ngrams(self, sents: list[list[str]]) -> None:
        self.ngram, self.bigram, self.unigram = defaultdict(Counter), defaultdict(Counter), Counter()
        for s in sents:
            ids = [0] * CTX + self._ids(s) + [1]
            for i in range(CTX, len(ids)):
                self.ngram[tuple(ids[i - 2:i])][ids[i]] += 1
                self.bigram[(ids[i - 1],)][ids[i]] += 1
                self.unigram[ids[i]] += 1

    def _init_params(self) -> None:
        r = np.random.default_rng(self.seed)
        V, E, H = self.V, self.emb, self.hid
        self.params = {"E": r.normal(0, 0.1, (V, E)), "W1": r.normal(0, 1 / math.sqrt(CTX * E), (CTX * E, H)), "b1": np.zeros(H),
                       "W2": r.normal(0, 1 / math.sqrt(H), (H, V)), "b2": np.zeros(V)}

    # ------------------------------------------------------------------ rede
    def _forward(self, X: np.ndarray):
        p = self.params
        e = p["E"][X].reshape(len(X), -1)
        h = np.tanh(e @ p["W1"] + p["b1"])
        z = h @ p["W2"] + p["b2"]
        z -= z.max(1, keepdims=True)
        pr = np.exp(z)
        pr /= pr.sum(1, keepdims=True)
        return e, h, pr

    def _loss(self, X, Y) -> float:
        if not len(X):
            return float("nan")
        tot = 0.0
        for i in range(0, len(X), 2048):
            _, _, pr = self._forward(X[i:i + 2048])
            tot += float(-np.log(pr[np.arange(len(pr)), Y[i:i + 2048]] + 1e-12).sum())
        return tot / len(X)

    def train(self, texts: list[str], epochs: int = 30, lr: float = 0.01, batch: int = 64, val_frac: float = 0.1, seed: int = 0,
              keep_weights: bool = False, time_budget: float | None = None) -> dict:
        """Treina (Adam) no texto dado. ``keep_weights`` continua do que já aprendeu (mesmo vocabulário) em vez de recomeçar."""
        import time
        t0 = time.time()
        sents = [s for t in texts for s in sentences(t)]
        if len(sents) < 3:
            return {"ok": False, "msg": "Texto de menos para treinar a linguagem (preciso de pelo menos 3 frases)."}
        r = np.random.default_rng(seed)
        order = r.permutation(len(sents))
        n_val = max(1, int(len(sents) * val_frac)) if len(sents) >= 20 else 0
        val = [sents[i] for i in order[:n_val]]
        tr = [sents[i] for i in order[n_val:]]
        if not (keep_weights and self.params):
            self._build_vocab(sents)
            self._init_params()
        self._count_ngrams(sents)                                      # o n-grama usa tudo (é só contagem)
        X, Y = self._samples(tr)
        Xv, Yv = self._samples(val) if val else (np.zeros((0, CTX), np.int32), np.zeros(0, np.int32))
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v2 = {k: np.zeros_like(v) for k, v in self.params.items()}
        step, loss = 0, float("nan")
        best_v, best_p, bad = float("inf"), None, 0
        for ep in range(epochs):
            perm = r.permutation(len(X))
            run, cnt = 0.0, 0
            for i in range(0, len(X), batch):
                b = perm[i:i + batch]
                xb, yb = X[b], Y[b]
                e, h, pr = self._forward(xb)
                run += float(-np.log(pr[np.arange(len(b)), yb] + 1e-12).sum())
                cnt += len(b)
                d = pr
                d[np.arange(len(b)), yb] -= 1.0
                d /= len(b)
                g = {"W2": h.T @ d, "b2": d.sum(0)}
                dh = (d @ self.params["W2"].T) * (1 - h * h)
                g["W1"], g["b1"] = e.T @ dh, dh.sum(0)
                de = (dh @ self.params["W1"].T).reshape(len(b), CTX, self.emb)
                gE = np.zeros_like(self.params["E"])
                np.add.at(gE, xb, de)
                g["E"] = gE
                step += 1
                for k, gr in g.items():
                    m[k] = 0.9 * m[k] + 0.1 * gr
                    v2[k] = 0.999 * v2[k] + 0.001 * gr * gr
                    self.params[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v2[k] / (1 - 0.999 ** step)) + 1e-8)
            loss = run / max(cnt, 1)
            if len(Xv):                                                # parada antecipada: guarda a época de menor perda na validação (contra decorar)
                vl = self._loss(Xv, Yv)
                if vl < best_v - 1e-3:
                    best_v, best_p, bad = vl, {k: v.copy() for k, v in self.params.items()}, 0
                else:
                    bad += 1
                    if bad >= 4:
                        break
            if time_budget and time.time() - t0 > time_budget:
                break
        if best_p is not None:
            self.params = best_p
            loss = self._loss(X, Y)
        self.stats.update(tokens=int(sum(len(s) for s in sents)), epochs=self.stats["epochs"] + ep + 1, loss=round(loss, 4),
                          train_ppl=round(math.exp(min(loss, 20)), 2),
                          val_ppl=round(math.exp(min(self._loss(Xv, Yv), 20)), 2) if len(Xv) else None, vocab=self.V, sentences=len(sents),
                          seconds=round(time.time() - t0, 1))
        return {"ok": True, **self.stats}

    # ------------------------------------------------------------------ geração
    def _probs(self, ctx: list[int], lam: float = 0.5) -> np.ndarray:
        """Próxima palavra: mistura da rede neural com o trigrama (recuo para bigrama e unigrama)."""
        c = (([0] * CTX) + ctx)[-CTX:]
        _, _, pr = self._forward(np.array([c], np.int32))
        pn = pr[0]
        ng = self.ngram.get(tuple(c[-2:])) or self.bigram.get((c[-1],))
        if not ng:
            return pn
        pg = np.zeros(self.V)
        tot = sum(ng.values())
        for k, v in ng.items():
            pg[k] = v / tot
        return lam * pn + (1 - lam) * pg

    def generate(self, prompt: str = "", max_words: int = 40, temperature: float = 0.7, top_k: int = 8, lam: float = 0.5, seed: int | None = None,
                 min_words: int = 6, _score: list | None = None, include_prompt: bool = True) -> str:
        if not self.params:
            return ""
        r = np.random.default_rng(seed)
        ctx = [self.idx[w] for w in tokenize(prompt) if w in self.idx]
        out: list[int] = list(ctx)
        seen: Counter = Counter()
        for _ in range(max_words):
            p = self._probs(out, lam)
            p[[0, 2]] = 0.0                                              # nunca <s> nem <unk>
            if len(out) - len(ctx) < min_words:
                p[1] = 0.0                                               # ainda não pode terminar
                for e in _END:
                    if e in self.idx:
                        p[self.idx[e]] = 0.0
            for k, c in seen.items():                                    # penaliza repetição
                p[k] /= 1.0 + 0.8 * c
            if p.sum() <= 0:
                break
            idx = np.argsort(-p)[:top_k]
            q = p[idx] ** (1.0 / max(temperature, 1e-3))
            q /= q.sum()
            k = int(r.choice(idx, p=q))
            if _score is not None:
                _score.append(math.log(float(p[k] / max(p.sum(), 1e-12)) + 1e-12))
            if k == 1:
                break
            out.append(k)
            seen[k] += 1
            if self.vocab[k] in _END and len(out) - len(ctx) >= min_words:
                break
        words = [self.vocab[i] for i in out[(0 if include_prompt else len(ctx)):]]
        if words and words[-1] not in _END:
            words.append(".")
        return detok(words)

    def generate_best(self, prompt: str = "", candidates: int = 10, seed: int | None = None, **kw) -> str:
        """Gera vários textos e fica com o mais provável (média do log da probabilidade), que termine em ponto e não repita palavras."""
        best, best_sc = "", -1e9
        for c in range(candidates):
            sc: list = []
            txt = self.generate(prompt, seed=None if seed is None else seed * 100 + c, _score=sc, **kw)
            if not txt:
                continue
            words = txt.lower().split()
            rep = 1.0 - len(set(words)) / max(1, len(words))
            val = (sum(sc) / max(1, len(sc))) - 2.0 * rep + (0.4 if txt.rstrip()[-1:] in ".!?" else -0.4) - (0.5 if re.search(r"\d|_|:", txt) else 0.0)
            if val > best_sc:
                best, best_sc = txt, val
        return best

    def perplexity(self, text: str) -> float | None:
        s = sentences(text)
        if not s or not self.params:
            return None
        X, Y = self._samples(s)
        return math.exp(min(self._loss(X, Y), 20))

    # ------------------------------------------------------------------ persistência
    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        ng = [[list(k), {str(a): b for a, b in v.items()}] for k, v in self.ngram.items()]
        bg = [[list(k), {str(a): b for a, b in v.items()}] for k, v in self.bigram.items()]
        np.savez_compressed(tmp, **{f"p_{k}": v for k, v in self.params.items()},
                            meta=np.array(json.dumps({"vocab": self.vocab, "emb": self.emb, "hid": self.hid, "seed": self.seed, "stats": self.stats,
                                                      "ngram": ng, "bigram": bg}, ensure_ascii=False)))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "NeuralLM":
        z = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        lm = cls(meta["emb"], meta["hid"], meta["seed"])
        lm.vocab = meta["vocab"]
        lm.idx = {w: i for i, w in enumerate(lm.vocab)}
        lm.params = {k[2:]: z[k] for k in z.files if k.startswith("p_")}
        lm.stats = meta["stats"]
        lm.ngram = defaultdict(Counter, {tuple(k): Counter({int(a): b for a, b in v.items()}) for k, v in meta["ngram"]})
        lm.bigram = defaultdict(Counter, {tuple(k): Counter({int(a): b for a, b in v.items()}) for k, v in meta["bigram"]})
        return lm
