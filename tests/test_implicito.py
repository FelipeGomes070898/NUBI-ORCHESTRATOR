"""Aprendizado por reforço implícito: a Nubi aprende lendo a sua reação, sem você dizer «certo»/«errado»."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from nubi import implicito as IM
from nubi.actions import converse
from nubi.brain import Nubi

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def brain(tmp_path):
    shutil.copytree(ROOT / "cerebro", tmp_path / "nb")
    return Nubi(tmp_path / "nb", autosave=False)


def _decide(n, text, label, kind, conf):
    n.think(text)
    out = {"reply": "x", "label": label, "kind": kind, "confidence": conf}
    IM.remember(n, text, out)
    return out


def test_similarity_ignores_stop_words():
    assert IM.similarity("lista meus projetos agora", "mostre meus projetos") >= 0.3
    assert IM.similarity("oi tudo bem", "liste meus projetos") == 0.0


def test_rephrase_after_failure_teaches_the_old_phrase_with_the_new_label(brain):
    old = "blorg zzqq projetos"
    _decide(brain, old, "", "unknown", 0.1)
    ev = IM.observe(brain, "blorg projetos aqui", {"label": "projetos", "kind": "intent", "confidence": 0.93})
    assert ev and ev["tipo"] == "relabel" and ev["para"] == "projetos"
    assert brain.think(old, record=False)["label"] == "projetos"
    assert brain.stats["implicit_relabel"] == 1 and brain.prefs["implicito"][-1]["motivo"] == "reformulou"


def test_exact_repeat_is_negative_without_relabel(brain):
    _decide(brain, "liste meus projetos", "projetos", "intent", 0.93)
    ev = IM.observe(brain, "liste meus projetos", {"label": "projetos", "kind": "intent", "confidence": 0.93})
    assert ev == {"tipo": "neg", "motivo": "repetiu"}


def test_moving_on_is_a_weak_capped_reward(brain):
    for i in range(IM.CAP + 3):
        _decide(brain, "liste meus projetos", "projetos", "intent", 0.93)
        ev = IM.observe(brain, "oi tudo bem", {"label": "saudacao", "kind": "intent", "confidence": 0.95})
        assert (ev is not None) == (i < IM.CAP), "depois do teto não reforça mais o mesmo rótulo"
    assert brain.stats["implicit_pos"] == IM.CAP


def test_no_reward_when_she_was_unsure_or_you_were_late(brain):
    _decide(brain, "xyz", "status", "unknown", 0.1)
    assert IM.observe(brain, "oi tudo bem", {"label": "saudacao", "kind": "intent", "confidence": 0.95}) is None
    _decide(brain, "blorg zzqq projetos", "", "unknown", 0.1)
    brain._prev["t"] -= IM.WINDOW + 5                               # passou muito tempo: já é outro assunto
    assert IM.observe(brain, "blorg projetos aqui", {"label": "projetos", "kind": "intent", "confidence": 0.93}) is None


def test_explicit_teaching_is_not_double_counted(brain):
    _decide(brain, "liste meus projetos", "projetos", "intent", 0.93)
    assert IM.observe(brain, "aprenda: oi => ola", {"label": "custom:oi", "kind": "custom", "confidence": 1.0, "learned": "x → resposta"}) is None


def test_it_happens_in_a_real_conversation_and_can_be_asked(brain):
    converse(brain, "liste meus projetos")
    out = converse(brain, "oi")
    assert out["implicit"]["tipo"] == "pos"
    rep = converse(brain, "o que você aprendeu sozinha?")["reply"]
    assert "Aprendi sozinha" in rep and "1 reforços fracos" in rep
    assert brain._prev is None                                      # o relatório não conta como assunto
