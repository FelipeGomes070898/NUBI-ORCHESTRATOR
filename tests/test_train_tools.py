"""Ferramentas de treino: avaliação (boletim), ensino em lote por arquivo e o treino completo pela linha de comando."""
import pytest
from pathlib import Path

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


# ------------------------------------------------------------------ rótulos esgotados, rebuild e frases inéditas
def _fill_labels(n, keep=0):
    """Ocupa os rótulos da rede (sobram ``keep``) para simular o cérebro cheio."""
    while len(n.labels) < n.capacity - keep:
        n.labels.append({"name": f"custom:enchimento{len(n.labels)}", "kind": "custom", "desc": "", "response": "", "n": 0})


def test_when_the_labels_run_out_teaching_degrades_to_a_text_card_instead_of_crashing(tmp_path):
    n = Nubi(tmp_path / "nb", bootstrap=False)
    _fill_labels(n)
    assert not n.has_room("custom:qualquer")
    r = n.chat("aprenda: qual é a cor do meu carro => O seu carro é vermelho")           # antes: ValueError derrubava o terminal
    assert "rótulos" in r["reply"] and r["learned"] == "par guardado como cartão"
    assert "vermelho" in n.chat("qual é a cor do meu carro")["reply"], "a busca nos cartões acha a resposta guardada"
    n.chat("aprenda que o meu carro é um fusca azul de 1975")                              # fato também não derruba
    assert any("fusca" in c["text"] for c in n.cards)
    assert n.stats["taught_as_card"] == 1


def test_batch_teaching_survives_a_full_brain_and_reports_what_became_a_card(tmp_path):
    n = Nubi(tmp_path / "nb", bootstrap=False)
    _fill_labels(n, keep=1)
    arq = tmp_path / "licao.txt"
    arq.write_text("primeira pergunta aqui => primeira resposta\nsegunda pergunta aqui => segunda resposta\nterceira pergunta aqui => terceira resposta\n", encoding="utf-8")
    r = teach_file(n, arq)
    assert r["answers"] == 1 and r["cards"] == 2
    from nubi.evaluate import format_teach
    assert "2 resposta(s) foram para a memória de textos" in format_teach(r)


def test_memory_and_language_saves_leave_no_temporary_files(tmp_path):
    n = Nubi(tmp_path / "nb")
    n.cards = [{"id": str(i), "topic": "nubi", "kind": "README", "title": "t", "text": f"A nubi aprende o sistema número {i} em segundo plano. A rede de picos decide o assunto.", "ref": "x"} for i in range(20)]
    assert n.train_language(epochs=2)["ok"]
    n.save()
    assert sorted(p.name for p in (tmp_path / "nb").iterdir()) == ["brain.npz", "lm.npz", "memory.npz", "mind.json"]


def test_stems_let_the_net_recognise_another_inflection_of_the_same_verb():
    from nubi import text as T
    a, b = T.features("treine a linguagem"), T.features("treinar linguagens")
    assert "p:trei" in a and "p:trei" in b and "p:ling" in a and "p:ling" in b
    assert not any(f.startswith("p:") for f in T.features("oi nubi"))


def test_rebuild_recreates_the_net_but_keeps_everything_that_was_taught(tmp_path):
    n = Nubi(tmp_path / "nb")
    n.chat("aprenda: qual é a minha comida favorita => Lasanha de berinjela")
    n.chat("aprenda que a feijoada se serve aos sábados na casa da vó")
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "README.md").write_text("# Loja\n\nA loja vende café e pão. O café é moído na hora.\n\n## Entregas\n\nEntregamos em toda a cidade. A entrega leva uma hora.\n")
    n.study(proj, max_cards_per_topic=10, epochs=1)
    cards, w_before = len(n.cards), n.net.w.copy()
    n.stats["rewards_pos"] = 123
    r = n.rebuild(force=False)
    assert r["ok"] and r["replayed"] >= 2 and r["cards"] == cards and r["backup"]
    assert (tmp_path / Path(r["backup"]).name / "brain.npz").exists(), "a pasta antiga fica guardada"
    assert not (n.net.w == w_before).all(), "a rede foi recriada"
    assert n.stats["rewards_pos"] == 123 and n.stats["rebuilt"] == 1
    assert n.chat("qual é a minha comida favorita?")["reply"] == "Lasanha de berinjela"
    assert "feijoada" in n.chat("quando se serve feijoada?")["reply"]
    assert n.chat("oi")["label"] == "saudacao"
    assert Nubi(tmp_path / "nb").chat("qual é a minha comida favorita?")["reply"] == "Lasanha de berinjela", "sobrevive ao reinício"


def test_cli_rebuild_and_eval_with_a_benchmark_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NUBI_HOME", str(tmp_path / "cerebro"))
    bench = tmp_path / "b.txt"
    bench.write_text("# frases inéditas\nolá, como vai você hoje -> saudacao\nme mostre o que posso pedir -> ajuda\nfrase com rótulo que não existe -> custom:nada\n", encoding="utf-8")
    assert main(["--eval", str(bench)]) == 0
    out = capsys.readouterr().out
    assert "Benchmark (2 frases inéditas" in out and "1 sem rótulo no cérebro" in out
    assert main(["--rebuild"]) == 0
    assert "Cérebro recriado" in capsys.readouterr().out


def test_the_shipped_brain_keeps_its_quality(tmp_path):
    """Guarda de regressão do cérebro que vai no projeto (cerebro/): não pode piorar sem alguém perceber."""
    import shutil
    from nubi.evaluate import parse_benchmark, run_benchmark
    root = Path(__file__).resolve().parents[1]
    shutil.copytree(root / "cerebro", tmp_path / "nb")
    n = Nubi(tmp_path / "nb", autosave=False)
    e = evaluate(n)
    assert e["full"] >= 0.97, f"rede + memória no que foi ensinado: {e['full']}"
    assert e["mood"] >= 0.8, f"humor: {e['mood']}"
    blind = run_benchmark(n, parse_benchmark((root / "licoes" / "benchmark_cego.txt").read_text(encoding="utf-8")))
    assert blind["n"] >= 30 and blind["full"] >= 0.5, f"frases inéditas do conjunto cego: {blind['full']} ({blind['wrong'][:3]})"
    assert n.chat("como exporto o cérebro?")["reply"].startswith("Rode «python -m nubi --export")


def test_you_is_not_a_stop_word_so_about_you_differs_from_about_a_topic():
    from nubi import text as T
    assert "voce" in T.tokens("me fale sobre você") and T.tokens("me fale sobre você") != T.tokens("fale sobre")
    assert "voce" in T.tokens("quem é você") and "voce" in T.tokens("o que vc faz") or "vc" in T.tokens("o que vc faz")


def test_the_benchmark_reports_how_often_it_is_right_when_it_decides_to_act(tmp_path):
    from nubi.actions import min_confidence
    from nubi.evaluate import run_benchmark
    n = Nubi(tmp_path / "nb")
    r = run_benchmark(n, [("oi", "saudacao"), ("quem é você", "quem_e"), ("zzz qqq www", "ajuda")])
    assert r["n"] == 3 and r["sure"] >= 2 and r["sure_ok"] >= 2 and 0 <= r["sure_acc"] <= 1
    assert all("confidence" in w for w in r["wrong"])
    assert min_confidence("intent") > min_confidence("topic")
    txt = format_eval({"examples": 1, "labels": 1, "cards": 0, "synapses": 1, "seconds": 0, "net": 1, "full": 1, "paraphrases": 0, "paraphrase": 1, "mood": 1,
                       "language": None, "by_kind": {}, "wrong": [], "bench": r})
    assert "Quando ela se arrisca a agir" in txt


# ------------------------------------------------------------------ sessão de treino cronometrada
def test_a_snapshot_undoes_a_round_that_made_things_worse(tmp_path):
    from nubi.sessao import restore, snapshot
    n = Nubi(tmp_path / "nb")
    s = snapshot(n)
    w, labels, mem, cards = n.net.w.copy(), len(n.labels), len(n.mem), len(n.cards)
    n.teach("uma frase nova qualquer sobre bolo de cenoura", "custom:bolo", kind="custom", response="receita")
    n.chat("aprenda que o bolo de cenoura leva três ovos")
    assert len(n.labels) == labels + 2 and not (n.net.w == w).all()           # a resposta ensinada e o rótulo de memória dos fatos
    restore(n, s)
    assert (n.net.w == w).all() and len(n.labels) == labels and len(n.mem) == mem and len(n.cards) == cards
    assert n.label_index("custom:bolo") is None
    assert n.chat("oi")["label"] == "saudacao", "continua funcionando depois de desfazer"


def test_a_variant_phrase_can_point_to_an_existing_answer_without_spending_a_label(tmp_path):
    n = Nubi(tmp_path / "nb")
    n.chat("aprenda: como exporto o cérebro => Use --export.")
    labels = len(n.labels)
    arq = tmp_path / "v.txt"
    arq.write_text("quero levar a minha nubi para outro pc -> custom:como-exporto-o-cerebro\ncomo mando a nubi para outra máquina -> custom:como-exporto-o-cerebro\n", encoding="utf-8")
    r = teach_file(n, arq)
    assert r["variants"] == 2 and len(n.labels) == labels
    assert n.think("quero levar a minha nubi para outro pc", kinds=("custom",))["label"] == "custom:como-exporto-o-cerebro"


def test_a_short_session_keeps_only_what_improves_and_never_reads_the_blind_set_to_decide(tmp_path):
    from nubi.sessao import sessao
    n = Nubi(tmp_path / "nb")
    dev = tmp_path / "dev.txt"
    dev.write_text("olá, tudo certo por aí -> saudacao\nme mostre as opções -> ajuda\nquem é você afinal -> quem_e\ncomo está o maestro -> status\n", encoding="utf-8")
    cego = tmp_path / "cego.txt"
    cego.write_text("bom dia, tudo bem -> saudacao\nlista os meus projetos -> projetos\n", encoding="utf-8")
    linhas = []
    r = sessao(n, minutes=1.2, bench=dev, cego=cego, log=linhas.append, min_round_seconds=15)
    assert r["ok"] and r["rounds"] >= 1 and r["end"]["score"] >= r["start"]["score"] - 1e-9, "a sessão nunca termina pior do que começou"
    assert r["blind_before"]["n"] == 2 and r["blind_after"]["n"] == 2
    txt = "\n".join(linhas)
    assert "ponto de partida" in txt and "CEGO (antes)" in txt and "CEGO (depois)" in txt and "fim:" in txt
    assert all(("CEGO" not in x) for x in linhas if "rodada" in x), "o conjunto cego não aparece nas rodadas"
    assert n.stats["sessions"] == 1 and Nubi(tmp_path / "nb").chat("oi")["label"] == "saudacao"


def test_cli_session_writes_a_log_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NUBI_HOME", str(tmp_path / "cerebro"))
    log = tmp_path / "sessao.log"
    assert main(["--sessao", "0.3", "--log", str(log)]) == 0
    assert "Sessão de 0.3 min" in capsys.readouterr().out and "ponto de partida" in log.read_text(encoding="utf-8")


def test_a_fact_line_that_mentions_an_arrow_is_still_a_fact():
    got = parse_lessons("fato: ensine com frase => resposta ou frase -> intenção\nfato: outra coisa -> aqui também\nfrase solta -> ajuda\n")
    assert got[0] == ("fact", "ensine com frase => resposta ou frase -> intenção", "")
    assert got[1] == ("fact", "outra coisa -> aqui também", "") and got[2] == ("pair", "frase solta", "ajuda")
