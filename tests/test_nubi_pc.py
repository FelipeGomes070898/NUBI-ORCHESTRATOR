from test_nubi import trained  # noqa: F401
"""Nubi no computador: pasta própria (NUBI_HOME), exportar/importar o cérebro, terminal e lançadores."""

import shutil

import subprocess

import zipfile

from pathlib import Path

import pytest

from nubi.brain import Nubi

ROOT = Path(__file__).resolve().parents[1]

def test_export_and_import_move_the_whole_brain_between_computers(trained, tmp_path):  # noqa: F811
    a = tmp_path / "a"
    shutil.copytree(trained.dir, a)
    n = Nubi(a)
    n.chat("aprenda: qual é o meu apelido => Chefe do canal")
    z = n.export_zip(tmp_path / "cerebro.zip")
    with zipfile.ZipFile(z) as zz:
        assert {"brain.npz", "mind.json", "LEIAME.txt"} <= set(zz.namelist())
    b = tmp_path / "pc" / "nubi"
    b.mkdir(parents=True)
    (b / "velho.txt").write_text("cérebro antigo")
    m = Nubi.import_zip(z, home=b)
    assert m.summary()["neurons"] == 800 and m.chat("qual é o meu apelido?")["reply"] == "Chefe do canal"
    backups = [p for p in b.parent.iterdir() if "antes_da_importacao" in p.name]
    assert backups and (backups[0] / "velho.txt").exists(), "a pasta antiga fica guardada"
    bad = tmp_path / "x.zip"
    with zipfile.ZipFile(bad, "w") as zz:
        zz.writestr("qualquer.txt", "nada")
    with pytest.raises(ValueError, match="não é um cérebro"):
        Nubi.import_zip(bad, home=tmp_path / "z")


def test_nubi_restudies_by_itself_when_the_system_changed_since_her_last_study(tmp_path, monkeypatch):
    from nubi import source as S
    from nubi.brain import Nubi
    n = Nubi(tmp_path / "nb", bootstrap=False)
    assert S.needs_restudy(n) is False                                   # nunca estudou: quem pede o primeiro estudo é o usuário
    n.study_state.update(status="done", at=1.0, source_hash="antigo")
    assert S.needs_restudy(n) is True                                    # estudou uma versão antiga do código
    n.study_state["source_hash"] = S.source_hash(S.default_root())
    assert S.needs_restudy(n) is False                                   # está em dia
    n.study_state.update(status="running", source_hash="antigo")
    assert S.needs_restudy(n) is False                                   # já estudando
