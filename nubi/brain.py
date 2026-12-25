"""Nubi: a IA do sistema, movida por uma rede neural de picos (SNN).

A SNN decide e aprende; a memória (cartões de conhecimento do código-fonte, fatos ensinados e respostas) fornece o conteúdo.
Nubi aprende A QUALQUER MOMENTO: quando você a ensina, quando você elogia/corrige (reforço), quando confirma ou cancela uma ação e
quando estuda o código-fonte do sistema. Tudo é salvo em disco (no Drive, se o painel usa o Drive) e funciona no seu PC e no Colab,
só com CPU.

Honestidade: é uma rede pequena (250–1000 neurônios). Ela associa frases a intenções/assuntos e escolhe ações; não é um modelo de
linguagem. As respostas vêm de trechos reais do código/README e do que você ensinou.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

import numpy as np

from ._compat import default_home
from . import text as T
from .snn import SpikingNet
from .lang import NeuralLM

STEPS = 40
DESIRED = 0.25
MOODS = ["ALERTA", "COMEMORAR", "OBSERVAR", "DESCANSAR"]
# humor ideal para cada sensor dominante: é o "ambiente" que dá recompensa no aprendizado por reforço do humor
MOOD_RULE = {"ERROR": "ALERTA", "SUCCESS": "COMEMORAR", "WORK": "OBSERVAR", "SILENCE": "DESCANSAR"}


class Nubi:
    KNN_GAIN = 2.8          # peso da lembrança de padrões de picos parecidos na decisão final
    KNN_OFFSET = 0.33       # semelhança mínima para a lembrança contar
    def __init__(self, home: Path | None = None, n_neurons: int = 800, seed: int = 7, autosave: bool = True, bootstrap: bool = True, min_synapses: int = 7000):
        self.dir = Path(home) if home else default_home()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.autosave = autosave
        self.lock = threading.RLock()
        self.sensors = {k: 0.0 for k in T.SENSORS}
        self.last: dict | None = None
        self.pending: dict | None = None
        self.history: list[dict] = []
        self.study_state = {"status": "idle", "done": 0, "total": 0, "stage": "", "cards": 0, "at": 0.0, "log": []}
        self.last_raster: list = []
        self.mem = np.zeros((0, 0), bool)            # memória de assinaturas de picos da camada oculta (uma por exemplo aprendido)
        self.mem_lab: list[str] = []
        self.prefs: dict = {}                        # preferências aprendidas (ex.: como pesquisar vídeos virais)
        self.last_counts: dict = {}
        self.examples: list[list[str]] = []          # tudo que foi ensinado: [frase, rótulo, tipo] (o currículo do aprendizado forçado)
        self._ex_keys: set = set()
        self.lm: NeuralLM | None = None              # linguagem neural (lm.npz), criada quando ela treina a fala
        if (self.dir / "brain.npz").exists() and (self.dir / "mind.json").exists():
            self.net = SpikingNet.load(self.dir / "brain.npz")
            self._load_mind()
            self._load_mem()
            self._load_lm()
            self.ensure_intents()
        else:
            self.net = SpikingNet(n_neurons, min_synapses=min_synapses, seed=seed)
            self.labels: list[dict] = []
            self.df: dict[str, int] = {}
            self.n_docs = 0
            self.cards: list[dict] = []
            self.stats = {"created": time.time(), "messages": 0, "taught": 0, "rewards_pos": 0, "rewards_neg": 0, "studied": 0}
            self._init_geometry()
            if bootstrap:
                from .actions import bootstrap_brain
                bootstrap_brain(self)
                self.save()
        self._init_geometry()
        if self.mem.shape[1] != self.net.n_hid:
            self.mem = np.zeros((0, self.net.n_hid), bool)

    def ensure_intents(self) -> None:
        """Cérebros salvos antes de uma intenção existir aprendem a nova com os exemplos dela (barato)."""
        from .actions import INTENTS
        missing = [n for n in INTENTS if self.label_index(n) is None]
        for name in missing:
            desc, phrases = INTENTS[name]
            self.add_label(name, "intent", desc)
            for ep in range(6):
                for ph in phrases:
                    self.teach(ph, name, kind="intent", passes=3, add_vocab=(ep == 0))
        if missing:
            self.save()

    # ------------------------------------------------------------------ geometria e rótulos
    def _init_geometry(self) -> None:
        self.npl = 4 if self.net.n_out >= 160 else 2                 # neurônios por rótulo
        self.capacity = self.net.n_out // self.npl
        self.n_sens = len(T.SENSORS)
        self.n_text = self.net.n_in - self.n_sens

    def has_room(self, name: str = "") -> bool:
        """Ainda cabe um rótulo novo (ou ``name`` já existe)? A rede tem um número fixo de populações de saída."""
        return (bool(name) and self.label_index(name) is not None) or len(self.labels) < self.capacity

    def store_pair(self, phrase: str, response: str) -> None:
        """Guarda «pergunta → resposta» como cartão de fato quando não sobra rótulo: a busca nos cartões a encontra depois (não treina a rede)."""
        with self.lock:
            self.cards = [c for c in self.cards if not (c.get("kind") == "fato" and c.get("title") == phrase[:60] and c.get("ref") == "ensinado por você (sem rótulo)")]
            self.cards.append({"id": f"par{len(self.cards)}{int(time.time() * 1000)}", "topic": "memoria", "kind": "fato", "title": phrase[:60], "text": response,
                               "ref": "ensinado por você (sem rótulo)"})
            self._learn_vocab(phrase + " " + response)
            self.stats["taught_as_card"] = self.stats.get("taught_as_card", 0) + 1

    def store_topic(self, topic: str, questions: list[str], answer: str) -> None:
        """Conhecimento de um assunto ensinado: o texto vira cartão, achado pelas perguntas (``source.match_question``) na hora.

        A rede só ganha o rótulo do ASSUNTO (um para todas as perguntas), guarda o padrão de picos da pergunta na memória (sem mexer nas sinapses) e aprende a reconhecê-lo no próximo aprendizado forçado (``force.curriculum``
        usa a primeira forma de cada pergunta). Medido: ensinar 168 perguntas direto nas sinapses derrubava o acerto antigo de 74 % para 13 % até o
        ``--force``; e mudar a contagem de palavras (``df``) ou treinar todas as formas ainda deixava as intenções antigas piores depois dele."""
        with self.lock:
            title = questions[0] if questions else answer[:60]
            self.cards = [c for c in self.cards if not (c.get("kind") == "fato" and c["topic"] == topic and c["title"] == title)]       # reensinar atualiza
            self.cards.append({"id": f"{topic}{len(self.cards)}{int(time.time() * 1000)}", "topic": topic, "kind": "fato", "title": title, "text": answer,
                               "perguntas": list(questions), "ref": "ensinado por você"})
            if self.has_room("topic:" + topic):
                self.add_label("topic:" + topic, "topic", self.prefs.get("assuntos", {}).get(topic, topic))
                self._remember_sig(self._sig(self.net.run(self.encode(title if questions else answer, {})[0], learn=False, steps=STEPS)["counts"]), "topic:" + topic)
            self.stats["taught"] += 1

    def label_neurons(self, i: int) -> np.ndarray:
        return np.arange(self.net.out0 + i * self.npl, self.net.out0 + (i + 1) * self.npl)

    def label_index(self, name: str) -> int | None:
        for i, l in enumerate(self.labels):
            if l["name"] == name:
                return i
        return None

    def add_label(self, name: str, kind: str, desc: str = "", response: str = "") -> int:
        with self.lock:
            i = self.label_index(name)
            if i is not None:
                if response:
                    self.labels[i]["response"] = response
                return i
            if len(self.labels) >= self.capacity:
                raise ValueError(f"A Nubi já usa todos os {self.capacity} rótulos da rede (use mais neurônios ou esqueça algum).")
            self.labels.append({"name": name, "kind": kind, "desc": desc, "response": response, "n": 0})
            return len(self.labels) - 1

    # ------------------------------------------------------------------ percepção
    def _idf(self) -> dict[str, float]:
        return T.idf_of(self.df, max(1, self.n_docs))

    def encode(self, text: str, sensors: dict | None = None) -> tuple[np.ndarray, int, int]:
        rates, new, total = T.encode(text, self.n_text, self._idf())
        s = sensors if sensors is not None else self.sensors
        sens = [float(np.clip(s.get(k, 0.0), 0, 1)) for k in T.SENSORS]
        return np.concatenate([np.array(rates), np.array(sens)]), new, total

    def _scores(self, counts: np.ndarray, cand: list[int] | None = None, vmean: np.ndarray | None = None) -> np.ndarray:
        sc = np.zeros(len(self.labels))
        for i in range(len(self.labels)):
            idx = self.label_neurons(i)
            sc[i] = counts[idx].sum() / (STEPS * self.npl * DESIRED)
            if vmean is not None:                                # a carga acumulada (ainda abaixo do limiar) desempata quem não chegou a disparar
                sc[i] += 0.6 * float(vmean[idx].mean())
        if cand is not None:
            mask = np.full(len(self.labels), -1.0)
            mask[cand] = 0.0
            sc = sc + mask
        return sc

    # ------------------------------------------------------------------ memória associativa de padrões de picos
    def _sig(self, counts: np.ndarray) -> np.ndarray:
        return counts[self.net.n_in:self.net.out0] > 0

    def _remember_sig(self, sig: np.ndarray, label: str) -> None:
        if self.mem.shape[1] != sig.shape[0]:
            self.mem = np.zeros((0, sig.shape[0]), bool)
        if len(self.mem):
            same = (self.mem_lab_arr() == label)
            if same.any():
                inter = (self.mem[same] & sig).sum(1)
                union = (self.mem[same] | sig).sum(1)
                if (inter / np.maximum(union, 1) > 0.97).any():
                    return                                              # exemplo praticamente idêntico: já lembro
        self.mem = np.vstack([self.mem, sig[None, :]])
        self.mem_lab.append(label)
        if self.mem_lab.count(label) > 120:                             # cada rótulo guarda no máximo 120 exemplos (os mais antigos saem)
            k = self.mem_lab.index(label)
            self.mem = np.delete(self.mem, k, axis=0)
            del self.mem_lab[k]

    def mem_lab_arr(self) -> np.ndarray:
        return np.array(self.mem_lab, dtype=object)

    def _knn(self, sig: np.ndarray) -> dict[str, float]:
        """Semelhança (Jaccard) entre o padrão de picos desta frase e os exemplos lembrados, por rótulo."""
        if not len(self.mem) or not sig.any():
            return {}
        inter = (self.mem & sig).sum(1)
        union = (self.mem | sig).sum(1)
        sim = inter / np.maximum(union, 1)
        out: dict[str, float] = {}
        labs = self.mem_lab_arr()
        for lab in set(self.mem_lab):
            v = sim[labs == lab]
            out[lab] = float(v.max())
        return out

    def think(self, text: str, sensors: dict | None = None, kinds: tuple[str, ...] | None = None, record: bool = True) -> dict:
        """Apresenta a frase à rede (sem aprender) e lê qual população de saída disparou mais."""
        with self.lock:
            x, new, total = self.encode(text, sensors if sensors is not None else {})      # frases são entendidas sem os sensores (eles alimentam o humor)
            r = self.net.run(x, learn=True, steps=STEPS, record=record)
            cand = [i for i, l in enumerate(self.labels) if not kinds or l["kind"] in kinds]
            sc = self._scores(r["counts"], cand, r["vmean"])
            knn = self._knn(self._sig(r["counts"]))
            for i, l in enumerate(self.labels):                          # decisão = saída da rede + lembrança de padrões de picos parecidos
                if l["name"] in knn and (kinds is None or l["kind"] in kinds):
                    sc[i] += self.KNN_GAIN * max(0.0, knn[l["name"]] - self.KNN_OFFSET)
            order = np.argsort(-sc)
            best = int(order[0]) if len(order) else -1
            top = float(sc[best]) if best >= 0 else 0.0
            second = float(sc[order[1]]) if len(order) > 1 else 0.0
            conf = 0.0 if top <= 0 else float(np.clip((top - max(second, 0)) / max(top, 1e-6), 0, 1) * min(1.0, top / 0.6))
            if best >= 0 and knn.get(self.labels[best]["name"], 0.0) >= 0.9:
                conf = max(conf, 0.9)                                   # lembrança quase exata de um exemplo aprendido: confiança alta
            if record:
                self.last_raster = [a.tolist() for a in r.get("raster", [])]
                self.last_counts = {"in": int(r["counts"][:self.net.n_in].sum()), "hid": int(r["counts"][self.net.n_in:self.net.out0].sum()),
                                    "out": int(r["counts"][self.net.out0:].sum())}
            th = {"text": text, "best": best, "label": self.labels[best]["name"] if best >= 0 else "", "kind": self.labels[best]["kind"] if best >= 0 else "",
                  "confidence": conf, "scores": {self.labels[i]["name"]: round(float(sc[i]), 3) for i in order[:6] if sc[i] > 0}, "new_words": new, "words": total,
                  "ranking": [(self.labels[i]["name"], float(sc[i])) for i in order[:5]], "elig": self.net.elig.copy(), "sig": self._sig(r["counts"]),
                  "similar": round(max(knn.values()), 2) if knn else 0.0}
            self.last = th
            return th

    # ------------------------------------------------------------------ aprendizagem
    def _learn_vocab(self, text: str) -> None:
        for f in T.features(text):
            self.df[f] = self.df.get(f, 0) + 1
        self.n_docs += 1

    def _record_example(self, text: str, label: str, kind: str) -> None:
        key = (T.norm(text).strip(), label)
        if key not in self._ex_keys and kind in ("intent", "topic", "custom") and len(self.examples) < 4000:
            self._ex_keys.add(key)
            self.examples.append([text, label, kind])

    def teach(self, text: str, label: str, kind: str = "custom", desc: str = "", response: str = "", passes: int = 3, add_vocab: bool = True,
              mu: float = 0.6, record: bool = True) -> dict:
        """Ensina: «para esta frase, o rótulo certo é este». Aprende em poucas apresentações (regra local de erro nas sinapses).
        ``mu`` é o passo da regra (o aprendizado forçado usa mais) e ``record`` guarda a frase no currículo."""
        with self.lock:
            i = self.add_label(label, kind, desc, response)
            if add_vocab:
                self._learn_vocab(text)
            x, _, _ = self.encode(text, {})
            groups = [self.label_neurons(j) for j, l in enumerate(self.labels) if l["kind"] != "mood"]
            if record:
                self._record_example(text, label, kind)
            info = self.net.teach(x, self.label_neurons(i), passes=passes, mu=mu, steps=STEPS, groups=groups)
            self._remember_sig(self._sig(self.net.run(x, learn=False, steps=STEPS)["counts"]), label)
            self.labels[i]["n"] = self.labels[i].get("n", 0) + 1
            self.stats["taught"] += 1
            return info

    def feedback(self, good: bool, strength: float = 1.0) -> dict:
        """Aprendizado por REFORÇO: recompensa/punição para o que a Nubi acabou de decidir (as sinapses marcadas pela decisão mudam)."""
        with self.lock:
            if not self.last:
                return {"ok": False, "msg": "Ainda não decidi nada para você avaliar."}
            th = self.last
            text, lab = th["text"], th["label"]
            pv = th.get("provider")
            if pv:                                                    # resposta que veio do provedor: se aprovada, a rede aprende (destilação)
                if good:
                    from .actions import _slug
                    self.teach(pv["q"], "custom:" + _slug(pv["q"]), kind="custom", desc=pv["q"][:60], response=pv["a"], passes=3)
                    self.stats["rewards_pos"] += 1
                    self.last = None
                    self._autosave()
                    return {"ok": True, "changed": 0, "learned": "resposta do provedor"}
                self.stats["rewards_neg"] += 1
                self.last = None
                return {"ok": True, "changed": 0}
            if good:
                # decisão certa: reforça o que disparou e ensina a associação com mais firmeza
                self.net.elig = th["elig"].copy()
                n = self.net.reward(+1.0 * strength)
                if lab:
                    self.teach(text, lab, kind=self.labels[th["best"]]["kind"], passes=1, add_vocab=False)
                self.stats["rewards_pos"] += 1
            else:
                self.net.elig = th["elig"].copy()
                n = self.net.reward(-1.0 * strength)
                if lab and th["best"] >= 0:                          # punição direta no rótulo errado: derruba o que levou a ele
                    x, _, _ = self.encode(text, {})
                    T_ = np.zeros(self.net.N)
                    for _ in range(2):
                        r = self.net.run(x, learn=False, steps=STEPS)
                        pre = np.minimum(1.0, r["counts"] / 3.0)
                        m = (self.net.kind == 2) & self.net.plastic
                        wrong = np.zeros(self.net.N)
                        wrong[self.label_neurons(th["best"])] = 1.0
                        self.net.w[m] = np.clip(self.net.w[m] - 0.03 * pre[self.net.pre[m]] * wrong[self.net.post[m]], 0.0, self.net.p.w_max)
                self._forget_nearest(th.get("sig"), lab)
                self.stats["rewards_neg"] += 1
            self._autosave()
            return {"ok": True, "changed": int(n)}

    def _forget_nearest(self, sig, label: str) -> None:
        if sig is None or not len(self.mem):
            return
        labs = self.mem_lab_arr()
        idx = np.nonzero(labs == label)[0]
        if not len(idx):
            return
        inter = (self.mem[idx] & sig).sum(1)
        union = (self.mem[idx] | sig).sum(1)
        sim = inter / np.maximum(union, 1)
        k = int(np.argmax(sim))
        if sim[k] > 0.5:
            self.mem = np.delete(self.mem, idx[k], axis=0)
            del self.mem_lab[int(idx[k])]

    def act(self, kinds: tuple[str, ...], text: str = "", sensors: dict | None = None, epsilon: float = 0.1, rng: np.random.Generator | None = None) -> dict:
        """Escolhe uma ação entre os rótulos de certos tipos. Se a rede não decide (ou por exploração), força uma tentativa injetando corrente no
        rótulo escolhido: assim nasce a marca de elegibilidade que a próxima recompensa/punição converte em aprendizado (reforço de verdade)."""
        with self.lock:
            rng = rng or np.random.default_rng()
            cand = [i for i, l in enumerate(self.labels) if l["kind"] in kinds]
            x, _, _ = self.encode(text, sensors)
            r = self.net.run(x, learn=True, steps=STEPS)
            sc = self._scores(r["counts"], cand)
            explored = False
            if sc[cand].max() <= 0 or rng.random() < epsilon:
                pick = int(rng.choice(cand))
                explored = True
                r = self.net.run(x, teacher={int(j): self.net.p.teacher_current for j in self.label_neurons(pick)}, learn=True, steps=STEPS)
            else:
                pick = int(np.argmax(sc))
            self.last = {"text": text, "best": pick, "label": self.labels[pick]["name"], "kind": self.labels[pick]["kind"], "confidence": 1.0,
                         "scores": {}, "elig": self.net.elig.copy(), "explored": explored,
                         "policy": (r["counts"].copy(), [self.label_neurons(i) for i in cand], cand.index(pick))}
            return self.last

    def reward(self, r: float) -> int:
        with self.lock:
            n = 0
            if self.last is not None:
                self.net.elig = self.last["elig"].copy()
                pol = self.last.get("policy")
                if pol:                                                    # gradiente de política sobre a decisão que acabou de ser tomada
                    self.net.policy_step(pol[0], pol[1], pol[2], r)
            n = self.net.reward(r)
            self.stats["rewards_pos" if r > 0 else "rewards_neg"] += 1
            return n

    def sense(self, studio=None) -> dict:
        """Atualiza os sensores a partir do estado real do sistema (produções rodando, erros, sucessos, silêncio)."""
        s = self.sensors
        for k in s:
            s[k] *= 0.6
        try:
            rows = studio.list_projects() if studio else []
            s["WORK"] = 1.0 if any(r.get("running") for r in rows) else s["WORK"]
            last = max(rows, key=lambda r: r.get("updated", 0), default=None)
            if last:
                st = str(last.get("status", ""))
                if st in ("failed", "error"):
                    s["ERROR"] = 1.0
                elif st in ("done", "completed"):
                    s["SUCCESS"] = max(s["SUCCESS"], 0.8)
            s["WEB"] = 1.0 if studio and studio.maestro_state() in ("up", "busy") else s["WEB"]
        except Exception:  # noqa: BLE001 - sentir nunca derruba a conversa
            pass
        s["SILENCE"] = max(s["SILENCE"], 0.0 if self.history and time.time() - self.history[-1]["t"] < 60 else 0.7)
        return s

    def mood(self, studio=None) -> dict:
        """Humor atual (ALERTA/COMEMORAR/OBSERVAR/DESCANSAR), escolhido pela rede a partir dos sensores."""
        self.sense(studio)
        with self.lock:
            x, _, _ = self.encode("", self.sensors)
            r = self.net.run(x, learn=False, steps=STEPS, rng=np.random.default_rng(1))
            cand = [i for i, l in enumerate(self.labels) if l["kind"] == "mood"]
            sc = self._scores(r["counts"], cand)
            i = int(np.argmax(sc))
            return {"mood": self.labels[i]["name"] if sc[i] > 0 else "OBSERVAR", "scores": {self.labels[j]["name"]: round(float(sc[j]), 2) for j in cand}}

    # ------------------------------------------------------------------ persistência
    def _mind(self) -> dict:
        return {"labels": self.labels, "df": self.df, "n_docs": self.n_docs, "cards": self.cards, "stats": self.stats, "history": self.history[-200:], "mem_lab": self.mem_lab,
                "sensors": self.sensors, "prefs": self.prefs, "examples": self.examples, "study": {k: v for k, v in self.study_state.items() if k != "log"}}

    def _load_mind(self) -> None:
        m = json.loads((self.dir / "mind.json").read_text(encoding="utf-8"))
        self.labels, self.df, self.n_docs = m["labels"], m["df"], m["n_docs"]
        self.cards, self.stats, self.history = m["cards"], m["stats"], m.get("history", [])
        self.prefs = m.get("prefs", {})
        self.examples = [list(e) for e in m.get("examples", [])]
        self._ex_keys = {(T.norm(e[0]).strip(), e[1]) for e in self.examples}
        self.study_state.update(m.get("study") or {})
        if self.study_state.get("status") == "running":
            self.study_state["status"] = "idle"

    def _load_mem(self) -> None:
        p = self.dir / "memory.npz"
        m = json.loads((self.dir / "mind.json").read_text(encoding="utf-8"))
        self.mem_lab = list(m.get("mem_lab", []))
        if p.exists() and self.mem_lab:
            z = np.load(p)
            n = int(z["n"])
            self.mem = np.unpackbits(z["mem"], axis=1)[:, :n].astype(bool)
        if len(self.mem) != len(self.mem_lab):
            self.mem, self.mem_lab = np.zeros((0, self.net.n_hid), bool), []

    def _load_lm(self) -> None:
        p = self.dir / "lm.npz"
        try:
            self.lm = NeuralLM.load(p) if p.exists() else None
        except Exception:  # noqa: BLE001 - um lm.npz estragado não derruba a Nubi: ela só treina a fala de novo
            self.lm = None

    def save(self) -> None:
        with self.lock:
            if self.lm is not None:
                self.lm.save(self.dir / "lm.npz")
            self.net.save(self.dir / "brain.npz")
            tmp_mem = self.dir / "memory.tmp.npz"                     # grava num arquivo temporário e troca: uma queda no meio não deixa a memória pela metade
            np.savez_compressed(tmp_mem, mem=np.packbits(self.mem, axis=1) if len(self.mem) else np.zeros((0, 1), np.uint8), n=np.array(self.mem.shape[1] if self.mem.ndim == 2 else 0))
            tmp_mem.replace(self.dir / "memory.npz")
            tmp = self.dir / "mind.json.tmp"
            tmp.write_text(json.dumps(self._mind(), ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.dir / "mind.json")

    def _autosave(self) -> None:
        if self.autosave:
            self.save()

    # ------------------------------------------------------------------ resumo
    def export_zip(self, dest: Path) -> Path:
        """Empacota o cérebro (pesos, memória e o que ela aprendeu) para levar a outro computador ou ao Colab."""
        import zipfile
        self.save()
        dest = Path(dest)
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
            for name in ("brain.npz", "memory.npz", "mind.json", "lm.npz"):
                p = self.dir / name
                if p.exists():
                    z.write(p, name)
            z.writestr("LEIAME.txt", "Cérebro da Nubi (pesos da rede de picos, memória, o que ela aprendeu e a linguagem neural).\n"
                                      "Para usar em outro computador: python -m nubi --import arquivo.zip\n")
        return dest

    @classmethod
    def import_zip(cls, src: Path, home: Path | None = None) -> "Nubi":
        """Substitui o cérebro atual pelo do arquivo (guardando uma cópia de segurança da pasta antiga)."""
        import shutil
        import zipfile
        home = Path(home) if home else default_home()
        with zipfile.ZipFile(src) as z:
            names = set(z.namelist())
            if not {"brain.npz", "mind.json"} <= names:
                raise ValueError("Este arquivo não é um cérebro da Nubi (faltam brain.npz e mind.json).")
            tmp = home.with_name(home.name + ".import_tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            for name in ("brain.npz", "memory.npz", "mind.json", "lm.npz"):
                if name in names:
                    (tmp / name).write_bytes(z.read(name))
        probe = cls(tmp, autosave=False, bootstrap=False)                  # prova que carrega antes de substituir
        if probe.net.N < 250:
            raise ValueError("Cérebro inválido.")
        if home.exists():
            bak = home.with_name(f"{home.name}.antes_da_importacao_{int(time.time())}")
            home.rename(bak)
        tmp.rename(home)
        return cls(home)

    def rebuild(self, force: bool = True, backup: bool = True) -> dict:
        """Recria a rede do zero (mesmo tamanho e semente) e reensina TUDO que ela sabia: lições, respostas, fatos, cartões estudados.

        Use quando a codificação do texto ou as frases de fábrica mudam (os pesos antigos deixam de servir) ou para zerar um cérebro bagunçado
        sem perder o que foi ensinado. Mantém linguagem neural, preferências, histórico e estatísticas. Guarda uma cópia da pasta antiga."""
        import shutil
        with self.lock:
            t0 = time.time()
            old_labels = [dict(l) for l in self.labels if l["kind"] in ("custom", "topic")]
            examples = [list(e) for e in self.examples]
            cards, prefs, stats, history, lm, study = self.cards, self.prefs, dict(self.stats), self.history, self.lm, dict(self.study_state)
            bak = None
            if backup and any((self.dir / f).exists() for f in ("brain.npz", "mind.json")):
                self.save()
                bak = self.dir.with_name(f"{self.dir.name}.antes_do_rebuild_{int(time.time())}")
                shutil.copytree(self.dir, bak)
            self.net = SpikingNet(self.net.N, seed=self.net.seed)
            self.labels, self.df, self.n_docs = [], {}, 0
            self.stats = {"created": stats.get("created", time.time()), "messages": 0, "taught": 0, "rewards_pos": 0, "rewards_neg": 0, "studied": 0}   # o reaquecimento do humor não soma nos contadores antigos
            self.examples, self._ex_keys = [], set()
            self.mem, self.mem_lab, self.last, self.pending = np.zeros((0, self.net.n_hid), bool), [], None, None
            self._init_geometry()
            self.mem = np.zeros((0, self.net.n_hid), bool)
            from .actions import bootstrap_brain
            bootstrap_brain(self)
            for l in old_labels:                                              # rótulos de assunto e respostas ensinadas voltam com o texto das respostas
                self.add_label(l["name"], l["kind"], l.get("desc", ""), l.get("response", ""))
            self.cards = cards
            for c in cards:
                self._learn_vocab(c["title"] + " " + c["text"])
            replayed = 0
            for text, label, kind in examples:
                if self.label_index(label) is not None:
                    self.teach(text, label, kind=kind, passes=3, add_vocab=True)
                    replayed += 1
            self.prefs, self.stats, self.history, self.lm = prefs, stats, history, lm
            self.study_state.update(study)
            self.stats["rebuilt"] = self.stats.get("rebuilt", 0) + 1
            rep = {"ok": True, "replayed": replayed, "labels": len(self.labels), "cards": len(self.cards), "backup": str(bak) if bak else "", "seconds": round(time.time() - t0, 1)}
            if force:
                from .force import force_learn
                f = force_learn(self)
                rep["forced"] = {k: f.get(k) for k in ("examples", "before", "after", "generalization_after", "seconds")}
            self.save()
            return rep

    def summary(self) -> dict:
        n = self.net
        return {"neurons": n.N, "input": n.n_in, "hidden": n.n_hid, "output": n.n_out, "synapses": n.synapses, "inhibitory": int(n.inhib.sum()),
                "labels": len(self.labels), "capacity": self.capacity, "cards": len(self.cards), "trials": n.trials, "reward_total": round(n.rewards, 1),
                "stats": self.stats, "study": {k: v for k, v in self.study_state.items() if k != "log"},
                "examples": len(self.examples), "language": (self.lm.stats if self.lm else None), "mean_weight_out": round(float(n.w[(n.kind == 2) & n.plastic].mean()), 4)}

    def chat(self, text: str, studio=None) -> dict:
        from .actions import converse
        return converse(self, text, studio)

    def study(self, root: Path | None = None, studio=None, background: bool = False, max_cards_per_topic: int = 40, epochs: int = 2) -> dict:
        from .source import study_source
        return study_source(self, root, background=background, max_cards_per_topic=max_cards_per_topic, epochs=epochs)

    # ------------------------------------------------------------------ aprendizado forçado e linguagem neural
    def force(self, **kw) -> dict:
        """Aprendizado FORÇADO: repete o treino nos erros, com paráfrases, até a rede acertar o que foi ensinado (veja force.py)."""
        from .force import force_learn
        return force_learn(self, **kw)

    def corpus(self) -> list[str]:
        """Texto para a linguagem neural: o que ela estudou, os fatos e as respostas que você ensinou."""
        out = [c["text"] for c in self.cards if c.get("text")]
        out += [l["response"] for l in self.labels if l.get("response")]
        out += list(getattr(self, "corpus_extra", []))                 # texto extra dado por você (--lang ARQUIVO)
        return out

    def train_language(self, epochs: int = 30, time_budget: float = 60.0, keep_weights: bool = False) -> dict:
        """Treina a linguagem neural (lang.py) no corpus que ela conhece."""
        with self.lock:
            lm = NeuralLM() if not (keep_weights and self.lm) else self.lm
            r = lm.train(self.corpus(), epochs=epochs, time_budget=time_budget, keep_weights=keep_weights and self.lm is not None)
            if r.get("ok"):
                self.lm = lm
                self.stats["language_trained"] = self.stats.get("language_trained", 0) + 1
                self._autosave()
            return r

    def speak(self, prompt: str = "", sentences: int = 2, seed: int | None = None) -> str:
        """Escreve com a linguagem neural, começando pelas palavras do ``prompt`` que ela conhece."""
        from . import source as S
        from .lang import tokenize
        if self.lm is None:
            return ""
        plain = {T.norm(w): w for w in self.lm.vocab}                  # «codigo» também acha «código»
        words = [plain.get(T.norm(w), w) for w in tokenize(prompt)]
        words = [w for w in words if w in self.lm.idx and w not in T.STOP]
        if not words and prompt:                                       # nenhuma palavra conhecida: começa pelo cartão mais parecido
            cards = S.search(self, prompt, None, k=1)
            if cards:
                words = [w for w in tokenize(cards[0]["text"]) if w in self.lm.idx][:3]
        seed_words = " ".join(words[-3:])
        out, ctx = [], seed_words
        for k in range(sentences):
            piece = self.lm.generate_best(ctx, seed=None if seed is None else seed + k, max_words=30, include_prompt=(k == 0))
            if not piece:
                break
            out.append(piece)
            ctx = " ".join(tokenize(piece)[-3:])
        return " ".join(out)
