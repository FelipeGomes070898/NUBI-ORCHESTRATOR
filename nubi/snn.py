"""Rede neural de picos (SNN) da Nubi: neurônios "integra-e-dispara com vazamento" (LIF).

Cada neurônio ACUMULA carga elétrica (potencial de membrana) que vaza com o tempo e DISPARA quando atinge o limiar; depois volta ao
repouso e fica um instante refratário. A rede tem de 250 a 1000 neurônios e milhares de sinapses (no mínimo 7000):

    entrada (texto + sensores)  →  camada oculta recorrente (80 % excitatória, 20 % inibitória)  →  saída (populações por rótulo)

Aprendizagem (sempre ligada, a qualquer momento):
* STDP com traço de elegibilidade: a ordem dos disparos (antes→depois reforça, depois→antes enfraquece) marca as sinapses "responsáveis";
* REFORÇO (R-STDP): uma recompensa (+) ou punição (−), mesmo atrasada, converte a marca em mudança de peso;
* ENSINO (professor): uma corrente injeta disparos no rótulo certo enquanto a entrada está ativa — é como "mostrar a resposta";
* homeostase: o limiar e a escala das sinapses se ajustam para a rede não ficar muda nem saturar.

É uma rede pequena e honesta: ela associa padrões (palavras/sensores → rótulos) e aprende com a sua experiência; não é um modelo de
linguagem e não gera texto livre.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Params:
    tau_m: float = 20.0          # constante de tempo da membrana (passos de 1 ms)
    v_th: float = 1.0            # limiar de disparo
    v_reset: float = 0.0
    refractory: int = 2
    tau_trace: float = 20.0      # traço do STDP
    tau_elig: float = 150.0      # traço de elegibilidade (tolera recompensa atrasada)
    a_plus: float = 1.0
    a_minus: float = 0.5
    lr: float = 0.05             # taxa de aprendizagem (por recompensa unitária) nas sinapses oculta→saída
    lr_hidden: float = 0.03      # fração da taxa nas sinapses entrada→oculta e oculta→oculta (a representação muda devagar)
    w_max: float = 1.2
    teacher_current: float = 0.45
    in_rate: float = 0.35        # probabilidade de pico por passo de um neurônio de entrada com intensidade 1
    steps: int = 40
    inh_frac: float = 0.2
    adapt_inc: float = 0.25      # adaptação do limiar a cada disparo (decai em ~50 passos)


class SpikingNet:
    """Rede LIF esparsa. Índices: [0, n_in) entrada (fontes de pico) | [n_in, n_in+n_hid) oculta | resto = saída."""

    def __init__(self, n_neurons: int = 800, min_synapses: int = 7000, seed: int = 7, params: Params | None = None):
        if not 250 <= n_neurons <= 1000:
            raise ValueError("A Nubi tem de 250 a 1000 neurônios.")
        self.p = params or Params()
        self.seed = seed
        self.N = n_neurons
        self.n_in = int(round(n_neurons * 0.25))
        self.n_out = int(round(n_neurons * 0.25))
        self.n_hid = n_neurons - self.n_in - self.n_out
        self.out0 = self.n_in + self.n_hid
        self.rng = np.random.default_rng(seed)
        self._build(min_synapses)
        self.reset_state()
        self.trials = 0
        self.rewards = 0.0

    # ------------------------------------------------------------------ estrutura
    def _build(self, min_synapses: int) -> None:
        r = np.random.default_rng(self.seed)
        n_in, n_hid, N = self.n_in, self.n_hid, self.N
        hid = np.arange(n_in, n_in + n_hid)
        out = np.arange(self.out0, N)
        self.inhib = np.zeros(N, bool)
        self.inhib[hid[r.random(n_hid) < self.p.inh_frac]] = True
        dens = {"ih": 0.10, "hh": 0.04, "ho": 0.20}
        for _ in range(20):                                   # sobe a densidade até haver sinapses suficientes (mínimo pedido)
            pre, post, kind = [], [], []
            for name, src, dst in (("ih", np.arange(n_in), hid), ("hh", hid, hid), ("ho", hid, out)):
                m = r.random((len(src), len(dst))) < dens[name]
                a, b = np.nonzero(m)
                a, b = src[a], dst[b]
                if name == "hh":
                    keep = a != b                                # sem auto-sinapse
                    a, b = a[keep], b[keep]
                pre.append(a); post.append(b); kind.append(np.full(len(a), {"ih": 0, "hh": 1, "ho": 2}[name]))
            S = sum(len(x) for x in pre)
            if S >= min_synapses:
                break
            dens = {k: min(0.9, v * 1.35) for k, v in dens.items()}
        # inibição lateral entre neurônios de saída (competição entre rótulos): fixa
        a, b = np.nonzero(r.random((len(out), len(out))) < 0.08)
        keep = a != b
        pre.append(out[a[keep]]); post.append(out[b[keep]]); kind.append(np.full(int(keep.sum()), 3))
        self.pre = np.concatenate(pre).astype(np.int32)
        self.post = np.concatenate(post).astype(np.int32)
        self.kind = np.concatenate(kind).astype(np.int8)
        S = len(self.pre)
        w = np.zeros(S)
        for k, (lo, hi) in {0: (0.025, 0.125), 1: (0.03, 0.14), 2: (0.0, 0.05)}.items():
            m = self.kind == k
            w[m] = r.uniform(lo, hi, int(m.sum()))
        w[self.kind == 3] = r.uniform(0.15, 0.30, int((self.kind == 3).sum()))
        self.w = w
        # sinal: sinapses saindo de neurônios inibitórios (e a lateral da saída) são negativas e fixas
        self.sign = np.where(self.inhib[self.pre] | (self.kind == 3), -1.0, 1.0)
        self.plastic = (self.kind != 3) & ~self.inhib[self.pre]
        self.w[self.inhib[self.pre]] = r.uniform(0.3, 0.6, int(self.inhib[self.pre].sum()))
        self.theta = np.zeros(N)                              # limiar adaptativo de longo prazo (homeostase)
        self.w0 = self.w.copy()

    @property
    def synapses(self) -> int:
        return int(len(self.pre))

    # ------------------------------------------------------------------ simulação
    def reset_state(self) -> None:
        self.v = np.zeros(self.N)
        self.refr = np.zeros(self.N, np.int16)
        self.tr = np.zeros(self.N)
        self.adapt = np.zeros(self.N)
        self.elig = np.zeros(self.synapses)
        self.spk = np.zeros(self.N, bool)

    def run(self, in_rates: np.ndarray, teacher: dict[int, float] | None = None, learn: bool = True, steps: int | None = None,
            record: bool = False, rng: np.random.Generator | None = None) -> dict:
        """Apresenta um estímulo. ``in_rates`` (n_in,) vale 0..1 (intensidade de cada neurônio de entrada).
        ``teacher``: {neurônio_de_saída: corrente} injeta disparos no rótulo-alvo. Devolve contagens de picos por neurônio."""
        p = self.p
        rng = rng or np.random.default_rng(12345)                  # determinístico: a mesma frase gera sempre o mesmo padrão de picos (treino = teste)
        steps = steps or p.steps
        self.reset_state()
        N, n_in = self.N, self.n_in
        counts = np.zeros(N, np.int32)
        vsum = np.zeros(N)
        raster = [] if record else None
        decay_m, decay_tr, decay_e = 1 - 1 / p.tau_m, math.exp(-1 / p.tau_trace), math.exp(-1 / p.tau_elig)
        decay_ad = math.exp(-1 / 50)
        teach_i = np.zeros(N)
        for j, c in (teacher or {}).items():
            teach_i[j] = c
        prob = np.clip(in_rates, 0, 1) * p.in_rate
        phase = rng.random(n_in)                                      # entrada: trens de picos regulares (acumulador de fase), sem sorteio a cada passo
        spk_prev = np.zeros(N, bool)
        sw = self.w * self.sign
        for _ in range(steps):
            I = np.zeros(N)
            act = spk_prev[self.pre]
            if act.any():
                I = np.bincount(self.post[act], weights=sw[act], minlength=N)
            v = self.v
            v *= decay_m
            v += I + teach_i + rng.normal(0, 0.01, N)
            v[self.refr > 0] = 0.0
            self.refr = np.maximum(self.refr - 1, 0)
            thr = p.v_th + self.theta + self.adapt
            spk = v >= thr
            phase += prob
            fire = phase >= 1.0
            phase[fire] -= 1.0
            spk[:n_in] = fire                                   # a entrada são fontes de picos regulares com a taxa pedida
            lif = spk.copy(); lif[:n_in] = False
            v[lif] = p.v_reset
            self.refr[lif] = p.refractory
            self.adapt = self.adapt * decay_ad + lif * p.adapt_inc
            if learn:                                          # STDP -> traço de elegibilidade
                self.elig *= decay_e
                post_s = spk[self.post]
                pre_s = spk[self.pre]
                self.elig += (p.a_plus * self.tr[self.pre] * post_s - p.a_minus * self.tr[self.post] * pre_s) * self.plastic
            self.tr = self.tr * decay_tr + spk
            counts += spk
            vsum += v
            spk_prev = spk
            if record:
                raster.append(np.nonzero(spk)[0].astype(np.int16))
        self.spk = spk_prev
        self.trials += 1
        out = {"counts": counts, "vmean": vsum / steps}
        if record:
            out["raster"] = raster
        return out

    # ------------------------------------------------------------------ aprendizagem
    def reward(self, r: float, scale: float = 1.0) -> int:
        """Recompensa (+) ou punição (−) para as sinapses marcadas pela ÚLTIMA apresentação (aprendizado por reforço)."""
        e = self.elig
        if not np.any(e):
            return 0
        mult = np.where(self.kind == 2, 1.0, self.p.lr_hidden)
        dw = self.p.lr * r * scale * mult * np.tanh(e)
        self.w = np.where(self.plastic, np.clip(self.w + dw, 0.0, self.p.w_max), self.w)
        self.rewards += float(r)
        self.elig = np.zeros_like(e)
        self._scale_outputs()
        return int(np.count_nonzero(dw))

    def teach(self, in_rates: np.ndarray, targets: np.ndarray, passes: int = 3, mu: float = 0.6, steps: int | None = None,
              groups: list[np.ndarray] | None = None, u_hi: float = 0.085, u_lo: float = 0.02) -> dict:
        """ENSINO (professor): mostra qual população de saída deve disparar para este estímulo.

        Regra local de erro com margem (delta normalizada, "gradiente substituto" sobre a corrente sináptica que cada neurônio de saída recebe):
        os neurônios do rótulo-alvo precisam receber corrente acima de ``u_hi`` (dispara); os demais rótulos, abaixo de ``u_lo`` (fica quieto).
        Só mudam as sinapses oculta→saída vindas de neurônios que de fato dispararam nesta apresentação. Aprende em poucas apresentações."""
        steps = steps or self.p.steps
        m = (self.kind == 2) & self.plastic
        allm = (self.kind == 2)
        pre_i, post_i = self.pre[m], self.post[m]
        tgt = np.zeros(self.N, bool)
        tgt[np.asarray(targets, int)] = True
        scope = np.zeros(self.N, bool)
        for g in (groups or [np.asarray(targets, int)]):
            scope[g] = True
        info = {"error": 0.0}
        for _ in range(passes):
            r = self.run(in_rates, learn=False, steps=steps)
            s = r["counts"] / steps
            s[: self.n_in] = 0.0
            s[self.out0:] = 0.0
            u = np.bincount(self.post[allm], weights=(self.w * self.sign)[allm] * s[self.pre[allm]], minlength=self.N)
            err = np.zeros(self.N)
            err[tgt] = np.maximum(0.0, u_hi - u[tgt])
            wrong = scope & ~tgt
            err[wrong] = -np.maximum(0.0, u[wrong] - u_lo)
            info["error"] = float(np.abs(err[self.out0:]).mean())
            if not np.any(np.abs(err[self.out0:]) > 0.004):
                break
            den = float((s ** 2).sum()) + 1e-9
            self.w[m] = np.clip(self.w[m] + mu * err[post_i] * s[pre_i] / den, 0.0, self.p.w_max)
        self.trials += 1
        return info

    def grow_readout(self, pre: np.ndarray, post: np.ndarray) -> int:
        """Sinaptogênese: cria sinapses oculta(excitatória)→saída que não existiam (peso 0, plásticas). O aprendizado forçado usa quando a
        conectividade esparsa da saída não basta para separar tudo o que foi ensinado."""
        pre, post = np.asarray(pre, np.int32), np.asarray(post, np.int32)
        k = len(pre)
        if not k:
            return 0
        self.pre, self.post = np.concatenate([self.pre, pre]), np.concatenate([self.post, post])
        self.kind = np.concatenate([self.kind, np.full(k, 2, np.int8)])
        self.w, self.w0 = np.concatenate([self.w, np.zeros(k)]), np.concatenate([self.w0, np.zeros(k)])
        self.sign, self.plastic = np.concatenate([self.sign, np.ones(k)]), np.concatenate([self.plastic, np.ones(k, bool)])
        self.reset_state()
        return k

    def grow(self, kind: int, pre: np.ndarray, post: np.ndarray, w: float | np.ndarray = 0.0) -> int:
        """Sinaptogênese geral: cria sinapses excitatórias plásticas de um tipo (0 entrada→oculta, 1 oculta→oculta, 2 oculta→saída) que ainda não existem.
        ``pre`` tem de ser neurônio excitatório da camada certa (quem chama escolhe). Devolve quantas criou (ignora pares repetidos)."""
        pre, post = np.asarray(pre, np.int64), np.asarray(post, np.int64)
        if not len(pre):
            return 0
        have = set(zip(self.pre[self.kind == kind].tolist(), self.post[self.kind == kind].tolist()))
        seen, keep = set(), []
        for i, (a, b) in enumerate(zip(pre.tolist(), post.tolist())):
            if (a, b) in have or (a, b) in seen or a == b or self.inhib[a]:
                continue
            seen.add((a, b))
            keep.append(i)
        k = len(keep)
        if not k:
            return 0
        keep = np.array(keep)
        wn = np.broadcast_to(np.asarray(w, float), pre.shape)[keep]
        self.pre, self.post = np.concatenate([self.pre, pre[keep].astype(np.int32)]), np.concatenate([self.post, post[keep].astype(np.int32)])
        self.kind = np.concatenate([self.kind, np.full(k, kind, np.int8)])
        self.w, self.w0 = np.concatenate([self.w, wn]), np.concatenate([self.w0, wn])
        self.sign, self.plastic = np.concatenate([self.sign, np.ones(k)]), np.concatenate([self.plastic, np.ones(k, bool)])
        self.reset_state()
        return k

    def prune(self, k: int, kinds: tuple[int, ...] = (0, 1, 2)) -> int:
        """Poda: remove as ``k`` sinapses plásticas e excitatórias de menor peso (as que menos contribuem). A lateral da saída e as inibitórias nunca são podadas."""
        cand = np.nonzero(self.plastic & np.isin(self.kind, kinds) & (self.sign > 0))[0]
        if not len(cand) or k <= 0:
            return 0
        drop = cand[np.argsort(self.w[cand], kind="stable")[:k]]
        keep = np.ones(self.synapses, bool)
        keep[drop] = False
        for name in ("pre", "post", "kind", "w", "w0", "sign", "plastic"):
            setattr(self, name, getattr(self, name)[keep])
        self.reset_state()
        return int(len(drop))

    def drive(self, s: np.ndarray) -> np.ndarray:
        """Corrente sináptica média por passo que cada neurônio recebe da camada oculta, dado o vetor de taxas ``s``."""
        allm = (self.kind == 2)
        return np.bincount(self.post[allm], weights=(self.w * self.sign)[allm] * s[self.pre[allm]], minlength=self.N)

    def policy_step(self, counts: np.ndarray, groups: list[np.ndarray], chosen: int, r: float, steps: int | None = None,
                    mu: float = 1.8, beta: float = 4.0, u_hi: float = 0.085) -> np.ndarray:
        """Aprendizado por REFORÇO (gradiente de política): a ação ``chosen`` (um grupo de saída) recebeu a recompensa ``r``.
        Recompensa positiva aumenta a corrente do grupo escolhido e reduz a dos outros na proporção da sua probabilidade; negativa faz o oposto.
        Local: usa só a atividade do neurônio oculto (pré), a escolha (pós) e o sinal de recompensa. Devolve as probabilidades antes do passo."""
        steps = steps or self.p.steps
        s = counts / steps
        s[: self.n_in] = 0.0
        s[self.out0:] = 0.0
        u = self.drive(s)
        ug = np.array([u[g].mean() for g in groups])
        z = np.exp(beta * (ug - ug.max()) / u_hi)
        p = z / z.sum()
        m = (self.kind == 2) & self.plastic
        err = np.zeros(self.N)
        for k, g in enumerate(groups):
            err[g] = (1.0 if k == chosen else 0.0) - p[k]
        den = float((s ** 2).sum()) + 1e-9
        self.w[m] = np.clip(self.w[m] + mu * u_hi * r * err[self.post[m]] * s[self.pre[m]] / den, 0.0, self.p.w_max)
        self.rewards += float(r)
        return p

    def _scale_outputs(self) -> None:
        """Escala sináptica: a soma dos pesos que chegam a cada neurônio de saída não foge do valor inicial (competição, sem saturar)."""
        m = (self.kind == 2)
        cur = np.bincount(self.post[m], weights=self.w[m], minlength=self.N)
        ref = np.bincount(self.post[m], weights=self.w0[m], minlength=self.N)
        f = np.ones(self.N)
        ok = cur > 1e-9
        f[ok] = np.clip((ref[ok] * 2.0) / cur[ok], 0.9, 1.0) if False else np.clip((ref[ok] * 3.0) / cur[ok], 0.0, 1.0) ** 0.5
        self.w[m] *= f[self.post[m]]

    def homeostasis(self, counts: np.ndarray, target: float = 3.0) -> None:
        """Ajuste lento do limiar da camada oculta: muito silenciosa → baixa; frenética → sobe."""
        h = slice(self.n_in, self.n_in + self.n_hid)
        rate = counts[h].mean()
        self.theta[h] += 0.002 * (rate - target) / max(target, 1e-6)
        np.clip(self.theta, -0.3, 1.0, out=self.theta)

    # ------------------------------------------------------------------ persistência
    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, w=self.w, w0=self.w0, theta=self.theta, pre=self.pre, post=self.post, kind=self.kind, inhib=self.inhib,
                            meta=np.array(json.dumps({"N": self.N, "seed": self.seed, "trials": self.trials, "rewards": self.rewards,
                                                      "params": self.p.__dict__})))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "SpikingNet":
        z = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        net = cls.__new__(cls)
        net.p = Params(**meta["params"])
        net.seed, net.N = meta["seed"], meta["N"]
        net.n_in = int(round(net.N * 0.25)); net.n_out = int(round(net.N * 0.25)); net.n_hid = net.N - net.n_in - net.n_out
        net.out0 = net.n_in + net.n_hid
        net.rng = np.random.default_rng(net.seed + meta["trials"])
        net.pre, net.post, net.kind, net.inhib = z["pre"], z["post"], z["kind"], z["inhib"]
        net.w, net.w0, net.theta = z["w"], z["w0"], z["theta"]
        net.sign = np.where(net.inhib[net.pre] | (net.kind == 3), -1.0, 1.0)
        net.plastic = (net.kind != 3) & ~net.inhib[net.pre]
        net.trials, net.rewards = meta["trials"], meta["rewards"]
        net.reset_state()
        return net
