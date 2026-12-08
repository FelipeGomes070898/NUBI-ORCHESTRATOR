"""Ferramentas de treino: avaliação (boletim), ensino em lote por arquivo e o treino completo pela linha de comando."""
import pytest

from nubi.__main__ import main
from nubi.brain import Nubi
from nubi.evaluate import evaluate, format_eval, parse_lessons, teach_file
from nubi.source import default_root, gather, source_hash

LICAO = """# uma lição por linha
qual é o nome do meu cachorro => O seu cachorro se chama Bolt.
abre o painel de controle -> status
fato: a nubi nasceu dentro do Archive Studio e hoje roda sozinha
A capital do Brasil é Brasília.
oi
"""


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return Nubi(tmp_path_factory.mktemp("nubi_train") / "nb")


def test_evaluation_reports_the_net_alone_paraphrases_mood_and_language(base):
    r = evaluate(base)
    assert r["ok"] and r["examples"] > 50 and r["paraphrases"] > 20
    assert 0 <= r["net"] <= 1 and 0 <= r["paraphrase"] <= 1 and 0 <= r["full"] <= 1 and r["full"] >= r["net"] - 0.05
    assert set(r["by_kind"]) == {"intent"} and r["language"] is None, "antes de estudar só há intenções"
    txt = format_eval(r)
    assert "Acerto só com a rede" in txt and "ainda não treinada" in txt
    assert base.stats["evaluated"] == 1 and base.stats["last_eval"]["net"] == r["net"]


def test_an_empty_brain_can_still_be_evaluated(tmp_path):
    n = Nubi(tmp_path / "vazia", bootstrap=False)
    r = evaluate(n)
    assert r["examples"] == 0 and r["net"] is None and "—" in format_eval(r)


def test_lessons_are_parsed_by_kind():
    got = parse_lessons(LICAO)
    assert got[0] == ("pair", "qual é o nome do meu cachorro", "O seu cachorro se chama Bolt.")
    assert got[1] == ("pair", "abre o painel de controle", "status")
    assert got[2] == ("fact", "a nubi nasceu dentro do Archive Studio e hoje roda sozinha", "")
    assert got[3] == ("fact", "A capital do Brasil é Brasília", "") and got[4] == ("fact", "oi", "")


def test_a_file_teaches_answers_intents_and_facts_in_one_go(base, tmp_path):
    arq = tmp_path / "licao.txt"
    arq.write_text(LICAO, encoding="utf-8")
    r = teach_file(base, arq)
    assert (r["answers"], r["intents"], r["facts"]) == (1, 1, 2) and r["skipped"] == ["oi"]
    assert base.chat("qual é o nome do meu cachorro?")["reply"] == "O seu cachorro se chama Bolt."
    assert base.think("abre o painel de controle", kinds=("intent",))["label"] == "status"
    assert "Brasília" in base.chat("qual é a capital do brasil?")["reply"]
    assert "avaliação" == base.chat("avalie-se")["learned"]


def test_study_skips_virtual_envs_and_hashes_the_same_files(tmp_path):
    proj = tmp_path / "p"
    (proj / ".venv" / "lib").mkdir(parents=True)
    (proj / "__pycache__").mkdir()
    (proj / "README.md").write_text("# P\n\nUm projeto.\n\n## Uso\n\nRode o app.\n")
    (proj / "app.py").write_text('"""Módulo do app."""\n')
    (proj / ".venv" / "lib" / "numpy.py").write_text('"""Não sou do projeto."""\n')
    (proj / "__pycache__" / "x.py").write_text('"""Cache."""\n')
    cards = gather(proj)
    assert [c["title"] for c in cards if c["kind"] == "módulo"] == ["app.py"]
    h1 = source_hash(proj)
    (proj / "app.py").write_text('"""Módulo do app, mudou."""\n')
    assert source_hash(proj) != h1, "mudar um módulo do projeto solo muda o hash (a Nubi percebe que ficou desatualizada)"
    assert (default_root() / "nubi" / "brain.py").exists(), "a pasta padrão de estudo é a raiz deste projeto"


def test_cli_eval_teach_and_train(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NUBI_HOME", str(tmp_path / "cerebro"))
    arq = tmp_path / "licao.txt"
    arq.write_text("qual é o meu time => O seu time é o Grêmio.\n", encoding="utf-8")
    assert main(["--teach", str(arq)]) == 0
    assert "1 respostas" in capsys.readouterr().out
    assert main(["--eval"]) == 0
    assert "Avaliação:" in capsys.readouterr().out
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "README.md").write_text("# Loja\n\nA loja vende café e pão. O café é moído na hora. O pão sai do forno às seis.\n\n## Entregas\n\nEntregamos em toda a cidade. A entrega leva uma hora. O pedido é feito pelo site.\n")
    assert main(["--train", str(proj)]) == 0
    out = capsys.readouterr().out
    assert "Antes:" in out and "Aprendizado forçado" in out and "Linguagem neural" in out and "Avaliação:" in out
    assert Nubi(tmp_path / "cerebro").chat("qual é o meu time")["reply"] == "O seu time é o Grêmio."
