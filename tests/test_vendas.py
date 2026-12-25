"""Vendas: anúncio honesto, reforço do gatilho, conta de lucro, lições por assunto e busca pela pergunta."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from nubi import crescimento as CR
from nubi import source as S
from nubi import text as T
from nubi import vendas as V
from nubi.actions import converse
from nubi.brain import Nubi
from nubi.evaluate import parse_benchmark, parse_lessons, run_questions, teach_file

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def brain(tmp_path):
    shutil.copytree(ROOT / "cerebro", tmp_path / "nb")
    return Nubi(tmp_path / "nb", autosave=False)


def test_request_is_split_into_product_price_audience_and_benefit():
    d = V.ler_pedido("uma caneca térmica por R$ 1.259,90 para quem trabalha fora, mantém o café quente")
    assert d == {"produto": "caneca térmica", "preco": "R$ 1.259,90", "publico": "quem trabalha fora", "beneficio": "mantém o café quente"}
    assert V._num("19.90") == 19.9 and V._num("1.200") == 1200


def test_ad_never_invents_and_leaves_gaps_marked(brain, monkeypatch):
    for g in V.GATILHOS:
        monkeypatch.setattr(V, "escolher", lambda *a, g=g, **k: g)
        r = V.anuncio(brain, "tênis", np.random.default_rng(0))
        assert V.GATILHOS[g][0] in r and "[prazo de entrega]" in r and "[preço total]" in r and "{" not in r
    assert "[depoimento verdadeiro" in V.GATILHOS["prova"][1]


def test_reinforcement_prefers_the_trigger_that_sells(brain):
    V.estado(brain)["placar"] = {g: [1000, 60 if g == "prova" else 10] for g in V.GATILHOS}
    rng = np.random.default_rng(1)
    picks = [V.escolher(brain, rng) for _ in range(200)]
    assert picks.count("prova") > 190
    V.estado(brain)["placar"] = {}
    assert len({V.escolher(brain, rng) for _ in range(200)}) == len(V.GATILHOS)          # sem dados, experimenta todos


def test_result_flow_in_chat(brain):
    assert "Primeiro peça" in converse(brain, "teve 200 visitas e 4 vendas")["reply"]
    converse(brain, "crie um anúncio de caneca por R$ 60")
    g = V.estado(brain)["ultimo"]["gatilho"]
    converse(brain, "teve 200 visitas e 4 vendas")
    assert V.estado(brain)["placar"][g] == [200, 4]
    converse(brain, "crie outro anúncio")
    assert V.estado(brain)["ultimo"]["gatilho"] != g
    assert "não fecham" in converse(brain, "teve 3 visitas e 9 vendas")["reply"]
    assert "poucos dados" in converse(brain, "qual gatilho vende mais?")["reply"]


def test_profit_math():
    r = V.lucro(T.norm("calcule o lucro: custo 20, preço 60, taxa 15%, frete 5, anúncio 8"))
    assert "R$ 18,00 de lucro" in r and "30 %" in r and "R$ 26,00 em anúncio" in r
    assert "perde dinheiro" in V.lucro(T.norm("calcule o lucro: custo 50, preço 40"))


@pytest.mark.parametrize("q", ["faça um vídeo sobre a lua", "abra a calculadora", "como vender na internet", "oi", "quantas vendas eu tive"])
def test_other_requests_are_not_sales_commands(q):
    assert V.parse(q) is None


def test_topic_lessons_cost_one_label_and_leave_the_net_alone(brain, tmp_path):
    f = tmp_path / "l.txt"
    f.write_text("sinonimos: gato, felino, bichano\nassunto: pets | Animais\no que o gato come | comida de gato => Ração.\nfato: gatos dormem muito\nassunto: -\nfrase solta => resposta solta\n", encoding="utf-8")
    assert [k for k, _p, _t in parse_lessons(f.read_text(encoding="utf-8"))] == ["syn", "topic", "pair", "fact", "topic", "pair"]
    n0 = len(brain.labels)
    w = brain.net.w.copy()
    brain.store_topic("pets", ["o que o gato come"], "Antiga.")
    assert len(brain.labels) == n0 + 1 and np.array_equal(w, brain.net.w)
    teach_file(brain, f)
    teach_file(brain, f)                                                                  # repetir atualiza, não duplica
    cs = [c for c in brain.cards if c["topic"] == "pets" and c["kind"] == "fato" and c.get("perguntas")]
    assert len(cs) == 1 and cs[0]["text"] == "Ração."
    assert S.match_question(brain, "o que o bichano come")[0]["text"] == "Ração."


def test_shipped_brain_knows_sales(brain):
    for q, part in (("como vender na internet", "Siga esta ordem"), ("o que é prova social", "Prova social"), ("como funciona a internet", "rede mundial"),
                    ("dá para fazer qualquer pessoa comprar qualquer produto", "Não.")):
        assert part in converse(brain, q)["reply"], q
    aj, cego = (ROOT / "licoes" / "benchmark_vendas.txt").read_text(encoding="utf-8").split("# CEGO")
    r = run_questions(brain, parse_benchmark(aj))
    assert r["n"] == 20 and r["ok"] >= 12
    c = run_questions(brain, parse_benchmark(cego))
    assert c["ok"] / c["answered"] >= 0.5                                                 # quando responde, acerta mais do que erra


def test_unsure_question_offers_neighbours(brain, monkeypatch):
    monkeypatch.setattr(S, "match_question", lambda n, q, t=None: (S.QuestionIndex(n).cards[0], 0.2))          # parecido, mas não o bastante
    monkeypatch.setattr(S, "search", lambda *a, **k: [])
    brain._qidx = S.QuestionIndex(brain)
    r = converse(brain, "encheram o carrinho e foram embora")
    assert "Seria uma destas" in r["reply"] and r["kind"] == "unknown"


def test_adding_a_number_of_synapses(brain):
    s0 = brain.net.synapses
    assert CR.parse(T.norm("Aumente as sinapses dele mais 3000")) == "somar" and CR.parse("aumente suas conexoes") == "crescer"
    converse(brain, "aumente suas sinapses em 700")
    assert brain.net.synapses == s0 + 700
    CR.estado(brain)["limite"] = s0 + 800
    assert "até o limite" in converse(brain, "crie mais 5 mil sinapses")["reply"] and brain.net.synapses == s0 + 800
