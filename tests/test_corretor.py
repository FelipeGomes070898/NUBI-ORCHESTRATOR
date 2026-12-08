"""Corretor de digitação moderado: entende erros, corrige em silêncio, avisa raramente e aprende com a sua reação."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from nubi.actions import converse
from nubi.brain import Nubi
from nubi.corretor import Lexico, corrigir

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def brain(tmp_path):
    shutil.copytree(ROOT / "cerebro", tmp_path / "nb")
    return Nubi(tmp_path / "nb", autosave=False)


@pytest.fixture()
def lex(brain):
    return Lexico(brain)


@pytest.mark.parametrize("typed,expected", [
    ("hojjje", "hoje"), ("amnhaa", "amanhã"), ("boaa tardee", "boa tarde"), ("bomdia", "bom dia"), ("como esta o sitema", "como esta o sistema"),
    ("crei um vidoe sobre a lua", "crie um vídeo sobre a lua"), ("kem é vc", "quem é você"),
])
def test_fixes_common_typos(lex, typed, expected):
    assert corrigir(typed, lex)[0] == expected


@pytest.mark.parametrize("fine", [
    "qual a capital da franca", "bora", "me mostre os projetos", "quem e voce", "tchau ate amanha", "Felipe quer ver o status", "faz um resumo", "oi", "fotossintese e legal", "a queda do muro de berlim", "sobremesa",
])
def test_does_not_touch_correct_or_unknown_words(lex, fine):
    assert corrigir(fine, lex)[0] == fine


def test_edit_distance_and_squeeze():
    from nubi.corretor import dist, squeeze
    assert dist("sistmea", "sistema", 2) == 1                       # letras vizinhas trocadas custam 1
    assert dist("abc", "xyz", 2) == 3                               # passou do limite
    assert squeeze("hojjje") == "hoje"


def test_typos_hurt_less_after_correction(brain, lex):
    """Mede em frases do benchmark com erros inseridos: o corretor recupera boa parte do que o erro tirou."""
    import random
    from nubi.evaluate import parse_benchmark
    items = parse_benchmark((ROOT / "licoes" / "benchmark.txt").read_text(encoding="utf-8"))
    rng = random.Random(3)

    def typo(w):
        if len(w) < 5:
            return w
        k, i = rng.randint(0, 2), rng.randint(1, len(w) - 3)
        return (w[:i] + w[i + 1] + w[i] + w[i + 2:], w[:i] + w[i] + w[i:], w[:i] + w[i + 1:])[k]

    bad_ok = fix_ok = 0
    for phrase, label in items:
        bad = " ".join(typo(w) if rng.random() < 0.5 else w for w in phrase.split())
        bad_ok += brain.think(bad, record=False)["label"] == label
        fix_ok += brain.think(corrigir(bad, lex)[0], record=False)["label"] == label
    assert fix_ok >= bad_ok + 0.1 * len(items)


def test_understands_typo_in_conversation(brain):
    assert converse(brain, "como esta o sitema")["label"] == "status"
    assert converse(brain, "liste meus projtos")["label"] == "projetos"
    assert converse(brain, "bomdia")["label"] == "saudacao"


def test_correction_notice_is_rare_and_short(brain):
    """Moderação: no máximo um aviso a cada 5 mensagens, nunca repete o mesmo e nunca avisa em abreviação."""
    first = converse(brain, "como esta o sitema")
    assert "entendi «sitema» como «sistema»" in first["reply"]
    second = converse(brain, "liste meus projtos")                  # logo depois: sem aviso
    assert "só um toque" not in second["reply"]
    for _ in range(5):
        converse(brain, "oi")
    again = converse(brain, "como esta o sitema")                   # a mesma palavra: não repete o aviso
    assert "só um toque" not in again["reply"]
    assert "só um toque" not in converse(brain, "kem é vc")["reply"]


def test_quiet_mode_and_back(brain):
    assert "não aviso mais" in converse(brain, "para de me corrigir")["reply"]
    assert "só um toque" not in converse(brain, "como esta o sitema")["reply"]
    assert converse(brain, "como esta o sitema")["label"] == "status"        # continua entendendo
    assert "de vez em quando" in converse(brain, "pode me corrigir")["reply"]


def test_refused_correction_is_never_repeated(brain):
    converse(brain, "como esta o sitema")
    converse(brain, "não, eu quis dizer outra coisa")
    c = brain.prefs["corretor"]
    assert "sitema" in c["recusadas"]
    from nubi.actions import _autocorrect
    assert _autocorrect(brain, "como esta o sitema")[0] == "como esta o sitema"


def test_accepted_spelling_becomes_automatic(brain):
    for _ in range(2):
        converse(brain, "liste meus projtos")
        converse(brain, "oi")
    c = brain.prefs["corretor"]
    assert c["grafias"]["projtos"][1] >= 2


def test_two_misunderstandings_offer_options(brain):
    converse(brain, "xyzzy qwerty")
    out = converse(brain, "asdf ghjk")
    assert "ajuda" in out["reply"].lower() and "já não entendi duas seguidas" in out["reply"].lower()
    assert "já não entendi duas seguidas" not in converse(brain, "asdf ghjk")["reply"]          # recomeça a contagem


def test_teaching_commands_are_not_rewritten(brain):
    out = converse(brain, "aprenda: bomdia => ola")
    assert "Aprendi" in out["reply"] and "bomdia" in out["reply"]
