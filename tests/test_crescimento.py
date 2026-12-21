"""Crescimento de conexões por reforço: criar/podar sinapses, o bandido que aprende onde vale a pena e as travas (limite, desfazer)."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from nubi import crescimento as CR
from nubi.actions import converse
from nubi.brain import Nubi
from nubi.force import curriculum
from nubi.snn import SpikingNet

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def brain(tmp_path):
    shutil.copytree(ROOT / "cerebro", tmp_path / "nb")
    return Nubi(tmp_path / "nb", autosave=False)


def _consistent(net):
    S = net.synapses
    return all(len(getattr(net, k)) == S for k in ("pre", "post", "kind", "w", "w0", "sign", "plastic"))


def test_net_grow_adds_only_new_excitatory_plastic_synapses():
    net = SpikingNet(300, seed=1)
    ex_h = [i for i in range(net.n_in, net.out0) if not net.inhib[i]]
    pre = np.array([ex_h[0]] * 6 + [ex_h[1]])
    post = np.array([net.out0 + j for j in range(6)] + [net.out0])
    s0 = net.synapses
    k = net.grow(2, pre, post, 0.0)
    assert k <= 7 and net.synapses == s0 + k and _consistent(net)
    assert net.grow(2, pre, post, 0.0) == 0                                   # nada repetido
    assert net.plastic[s0:].all() and (net.sign[s0:] > 0).all() and (net.kind[s0:] == 2).all()
    inh = int(np.nonzero(net.inhib)[0][0])
    assert net.grow(1, np.array([inh]), np.array([ex_h[0]])) == 0             # fonte inibitória não vira excitatória


def test_net_prune_removes_the_weakest_plastic_excitatory_only():
    net = SpikingNet(300, seed=1)
    lateral = int((net.kind == 3).sum())
    s0 = net.synapses
    w_before = np.sort(net.w[net.plastic & (net.sign > 0)])
    k = net.prune(500)
    assert k == 500 and net.synapses == s0 - 500 and _consistent(net)
    assert int((net.kind == 3).sum()) == lateral                              # a lateral da saída é intocável
    assert np.sort(net.w[net.plastic & (net.sign > 0)])[0] >= w_before[499] - 1e-12


def test_candidates_follow_activity_and_never_repeat_existing(brain):
    items = curriculum(brain)
    pre, post = CR.candidatas(brain, "ho", 200, items, np.random.default_rng(0))
    assert len(pre) == 200 and len(set(zip(pre.tolist(), post.tolist()))) == 200
    net = brain.net
    assert (pre >= net.n_in).all() and (pre < net.out0).all() and (post >= net.out0).all() and not net.inhib[pre].any()
    have = set(zip(net.pre[net.kind == 2].tolist(), net.post[net.kind == 2].tolist()))
    assert not have & set(zip(pre.tolist(), post.tolist()))
    for arm in ("ih", "hh"):
        a, b = CR.candidatas(brain, arm, 100, items, np.random.default_rng(1))
        assert len(a) == 100 and not net.inhib[a].any() and (b >= net.n_in).all() and (b < net.out0).all()


class FakeWorld:
    """Ambiente de mentira: a nota sobe com sinapses oculta→saída novas e desce com as outras. Mostra se o bandido aprende o braço bom."""

    def __init__(self, brain, monkeypatch):
        self.base = 0.5
        monkeypatch.setattr(CR, "_retreinar", lambda n, seed: None)
        monkeypatch.setattr(CR, "_medir", self.medir)
        self.k0 = CR.contagem(brain.net)
        self.k_ho0 = self.k0["ho"]

    def medir(self, n, dev, held, ex):
        k = CR.contagem(n.net)
        return {"score": 0.5 + 4e-5 * (k["ho"] - self.k0["ho"]) - 4e-5 * (k["ih"] - self.k0["ih"] + k["hh"] - self.k0["hh"])}


def test_bandit_learns_that_growing_the_readout_pays(brain, monkeypatch):
    world = FakeWorld(brain, monkeypatch)
    rng = np.random.default_rng(3)
    best = {"score": 0.5}
    items = curriculum(brain)
    for i in range(30):
        r = CR.rodada(brain, [], [], items, best, rng, seed=i, log=lambda m: None)
        if r["accepted"]:
            best = r["m"]
    c = CR.estado(brain)
    assert c["q"]["ho"] > c["q"]["ih"] and c["q"]["ho"] > c["q"]["hh"]
    assert c["vezes"]["ho"] >= max(c["vezes"]["ih"], c["vezes"]["hh"])
    assert CR.contagem(brain.net)["ho"] > world.k_ho0


def test_rejected_round_restores_the_structure_but_keeps_what_the_bandit_learned(brain, monkeypatch):
    monkeypatch.setattr(CR, "_retreinar", lambda n, seed: None)
    monkeypatch.setattr(CR, "_medir", lambda n, dev, held, ex: {"score": 0.4})        # sempre pior que o melhor (0.5)
    c = CR.estado(brain)
    c["q"] = {a: 0.0 for a in CR.ARMS}
    c["q"]["hh"] = 9.0                                                                   # força a escolha do braço hh
    s0 = brain.net.synapses
    r = CR.rodada(brain, [], [], curriculum(brain), {"score": 0.5}, np.random.default_rng(0), log=lambda m: None)
    assert not r["accepted"] and brain.net.synapses == s0 and _consistent(brain.net)
    c2 = CR.estado(brain)
    assert c2["vezes"][r["arm"]] == 1 and c2["q"][r["arm"]] < (9.0 if r["arm"] == "hh" else 0.0)


def test_limit_blocks_growth_but_pruning_and_control_remain(brain):
    c = CR.estado(brain)
    c["limite"] = brain.net.synapses                                                     # sem folga
    rng = np.random.default_rng(0)
    assert all(CR.escolher(c, brain.net, rng, eps=1.0) in ("nada", "podar") for _ in range(40))


def test_pruning_is_rewarded_when_accuracy_holds(brain, monkeypatch):
    monkeypatch.setattr(CR, "_retreinar", lambda n, seed: None)
    monkeypatch.setattr(CR, "_medir", lambda n, dev, held, ex: {"score": 0.5})            # igual: podar sem piorar é bom
    c = CR.estado(brain)
    c["q"] = {a: 0.0 for a in CR.ARMS}
    c["q"]["podar"] = 9.0
    s0 = brain.net.synapses
    r = CR.rodada(brain, [], [], curriculum(brain), {"score": 0.5}, np.random.default_rng(0), log=lambda m: None)
    assert r["arm"] == "podar" and r["accepted"] and brain.net.synapses == s0 - CR.PASSO0


def test_session_action_and_cli_flag_exist(brain, monkeypatch):
    from nubi.sessao import sessao
    monkeypatch.setattr(CR, "_retreinar", lambda n, seed: None)
    FakeWorld(brain, monkeypatch)
    lines = []
    rep = sessao(brain, 0.6, log=lines.append, acts=["crescer"], min_round_seconds=0.3)
    assert rep["rounds"] >= 1 and any("crescimento:" in l for l in lines) and rep["history"][0]["action"] == "crescer"


def test_chat_commands(brain):
    out = converse(brain, "quantas conexões você tem?")["reply"]
    assert f"{brain.net.synapses:,}".replace(",", ".") in out and "limite" in out.lower()
    assert "Limite de conexões: 100.000" in converse(brain, "limite de conexões 100 mil")["reply"]
    assert CR.estado(brain)["limite"] >= brain.net.synapses
    assert "sozinha" in converse(brain, "pode crescer sozinha")["reply"] and CR.estado(brain)["auto"] is True
    assert "só cresço quando você mandar" in converse(brain, "não cresça sozinha")["reply"] and CR.estado(brain)["auto"] is False


def test_chat_grow_runs_a_short_session(brain, monkeypatch):
    FakeWorld(brain, monkeypatch)
    monkeypatch.setattr("nubi.sessao.time.time", __import__("time").time)
    from nubi import sessao as SS
    orig = SS.sessao
    monkeypatch.setattr(SS, "sessao", lambda n, minutes, **kw: orig(n, 0.6, **{**kw, "min_round_seconds": 0.3}))
    out = converse(brain, "cresça")["reply"]
    assert "Tentei crescer" in out and "Conexões" in out and "rodadas" in out and " 0 rodadas" not in out


def test_errors_build_pressure_and_she_offers_once_in_a_while(brain):
    c = CR.estado(brain)
    for _ in range(12):
        CR.pressionar(brain)
    brain.stats["messages"] = 200
    out = {"reply": "ok"}
    CR.depois_da_resposta(brain, out)
    assert "Posso tentar criar mais conexões" in out["reply"]
    again = {"reply": "ok"}
    CR.depois_da_resposta(brain, again)                                                   # não repete a oferta tão cedo
    assert again["reply"] == "ok"


def test_min_synapses_flag_builds_a_denser_net():
    assert SpikingNet(300, min_synapses=20000, seed=1).synapses >= 20000
    assert SpikingNet(300, seed=1).synapses < 20000
