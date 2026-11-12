"""A Nubi fora do Archive Studio: terminal, estudo de uma pasta qualquer e cérebro portátil."""
from pathlib import Path

from nubi.__main__ import main
from nubi.brain import Nubi


def test_terminal_says_one_sentence_and_exits(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NUBI_HOME", str(tmp_path / "cerebro"))
    assert main(["--say", "oi, tudo bem?"]) == 0
    out = capsys.readouterr().out
    assert "Nubi:" in out and len(out.strip().splitlines()) >= 2


def test_it_studies_any_folder_and_remembers_it(tmp_path):
    proj = tmp_path / "meu_projeto"
    proj.mkdir()
    (proj / "README.md").write_text("# Meu projeto\n\nEste programa organiza receitas de cozinha e calcula o tempo de forno de cada prato.\n\n## Como usar\n\nAbra a lista de receitas e escolha uma.\n")
    (proj / "app.py").write_text('"""Calcula o tempo de forno de cada receita."""\n\ndef tempo_de_forno(receita):\n    """Devolve os minutos de forno da receita."""\n    return 40\n')
    n = Nubi(tmp_path / "nb")
    r = n.study(proj, max_cards_per_topic=10, epochs=1)
    assert r["status"] == "done" and r["cards"] >= 2
    n.save()
    assert Nubi(tmp_path / "nb").summary()["cards"] == r["cards"]
