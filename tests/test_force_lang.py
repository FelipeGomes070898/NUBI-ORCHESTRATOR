"""Aprendizado forçado (treinar até acertar, com sinaptogênese) e linguagem neural (modelo de linguagem em numpy)."""
import numpy as np

from nubi.__main__ import main
from nubi.brain import Nubi
from nubi.force import curriculum, force_learn, mood_accuracy, predict_net, variants
from nubi.lang import NeuralLM, detok, sentences, tokenize

TEXTO = ("A nubi aprende o sistema em segundo plano. A rede de picos decide qual assunto a pergunta trata. O aprendizado forçado repete o treino nos erros. "
         "A linguagem neural escreve frases com o que foi estudado. A memória guarda padrões de picos de cada exemplo. O humor vem dos sensores do sistema. "
         "A nubi estuda o código e o readme da pasta. A rede cria sinapses novas quando precisa separar tudo. O reforço premia a decisão certa. ") * 4


def _nubi(tmp_path):
    return Nubi(tmp_path / "nb")


def test_teaching_is_recorded_as_a_curriculum_and_survives_a_restart(tmp_path):
    n = _nubi(tmp_path)
    n.teach("qual a cor do céu", "custom:cor-do-ceu", kind="custom", response="azul")
    n.save()
    n2 = Nubi(tmp_path / "nb")
    assert ["qual a cor do céu", "custom:cor-do-ceu", "custom"] in n2.examples
    assert any(lab == "custom:cor-do-ceu" for _t, lab, _k in curriculum(n2))


def test_variants_are_paraphrases_not_copies():
    rng = np.random.default_rng(0)
    v = variants("mostre meus projetos recentes agora", rng, 2)
    assert v and all(x != "mostre meus projetos recentes agora" for x in v)
    assert variants("oi", rng, 2) == []


def test_forced_learning_raises_net_only_accuracy_and_keeps_the_mood(tmp_path):
    n = _nubi(tmp_path)
    for i in range(6):                                                   # muitos exemplos parecidos: o ensino normal tem dificuldade
        n.teach(f"quando eu disser palavra{i} comum alfa beta", f"custom:regra{i}", kind="custom", response=f"resposta {i}", passes=1)
    r = force_learn(n, time_budget=90)
    # Com 196 frases de partida + 6 regras parecidas a saída linear da rede chega a ~85 % sozinha (era ~96 % com 58 frases): é a troca por generalizar
    # melhor em frases inéditas (33 % -> 63 %). A decisão completa, com a memória de padrões, segue em ~99 %.
    assert r["ok"] and r["after"] >= 0.8 and r["after"] >= r["before"] + 0.3
    assert sum(n.think(f"quando eu disser palavra{i} comum alfa beta", kinds=("custom",), record=False)["label"] == f"custom:regra{i}" for i in range(6)) == 6
    assert r["generalization_after"] >= r["generalization_before"]
    assert r["mood_after"] >= r["mood_before"] - 0.05, "corrigir frases não pode estragar o humor"
    assert r["synapses_grown"] >= 0 and n.net.synapses >= 7000
    pred, _ = predict_net(n, "quando eu disser palavra3 comum alfa beta")
    assert pred == "custom:regra3"


def test_forced_learning_survives_save_and_load_and_chat_still_works(tmp_path):
    n = _nubi(tmp_path)
    n.teach("qual é a senha do cofre", "custom:cofre", kind="custom", response="é segredo", passes=1)
    assert n.force(time_budget=60)["ok"]
    n.save()
    n2 = Nubi(tmp_path / "nb")
    assert n2.net.synapses == n.net.synapses
    assert "segredo" in n2.chat("qual é a senha do cofre")["reply"]
    assert mood_accuracy(n2) >= 0.7


def test_chat_command_forces_learning(tmp_path):
    n = _nubi(tmp_path)
    out = n.chat("force o aprendizado")
    assert "Aprendizado forçado" in out["reply"] and out["label"] == "forcar_aprendizado"


def test_language_model_learns_and_generates_from_its_corpus():
    lm = NeuralLM(emb=16, hid=48)
    r = lm.train([TEXTO], epochs=25, seed=1)
    assert r["ok"] and r["train_ppl"] < 40 and r["vocab"] > 20
    txt = lm.generate("a rede", seed=3)
    assert txt and txt[0].isupper() and txt.rstrip()[-1] in ".!?"
    assert all(w in lm.vocab or w in ".,;:!?" for w in tokenize(txt))
    assert lm.perplexity("A rede de picos decide qual assunto a pergunta trata.") < lm.perplexity("zzz qqq www xxx yyy kkk.")


def test_language_model_roundtrip_gives_the_same_text(tmp_path):
    lm = NeuralLM(emb=16, hid=32)
    lm.train([TEXTO], epochs=8, seed=1)
    lm.save(tmp_path / "lm.npz")
    lm2 = NeuralLM.load(tmp_path / "lm.npz")
    assert lm.generate("a nubi", seed=5) == lm2.generate("a nubi", seed=5)


def test_tokenizer_and_detok():
    assert tokenize("Olá, **mundo**! ⟨x.py:1⟩") == ["olá", ",", "mundo", "!"]
    assert detok(["olá", ",", "mundo", "."]) == "Olá, mundo."
    assert len(sentences("Uma frase aqui. Outra frase aqui também.")) == 2


def test_nubi_speaks_after_studying_and_remembers_the_language(tmp_path):
    n = _nubi(tmp_path)
    n.cards = [{"id": str(i), "topic": "nubi", "kind": "README", "title": "t", "text": TEXTO.split(". ")[i % 9] + ".", "ref": "x"} for i in range(40)]
    r = n.train_language(epochs=20)
    assert r["ok"]
    assert n.speak("a nubi")
    n.save()
    assert Nubi(tmp_path / "nb").lm is not None
    assert "linguagem neural" in n.chat("fale sobre a rede")["reply"]


def test_cli_force_and_write(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NUBI_HOME", str(tmp_path / "cerebro"))
    assert main(["--force"]) == 0
    assert "Aprendizado forçado" in capsys.readouterr().out
    arq = tmp_path / "texto.txt"
    arq.write_text(TEXTO, encoding="utf-8")
    assert main(["--lang", str(arq)]) == 0
    assert "Linguagem neural" in capsys.readouterr().out
    assert main(["--write", "a rede"]) == 0
    assert len(capsys.readouterr().out.strip()) > 10
