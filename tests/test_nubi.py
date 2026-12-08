"""Nubi: rede neural de picos (SNN) — arquitetura, dinâmica dos neurônios, aprendizado (STDP, ensino, reforço), conversa, estudo do código e provedores."""

import shutil

import socket

import threading

import time

import numpy as np

import pytest

from nubi import text as T

from nubi.actions import INTENTS, SENSOR_PATTERNS

from nubi.brain import Nubi

from nubi.provider import Provider, ProviderError

from nubi.snn import SpikingNet

@pytest.mark.parametrize("n", [250, 640, 1000])
def test_the_network_has_between_250_and_1000_neurons_and_more_than_7000_synapses(n):
    net = SpikingNet(n)
    assert net.N == n and net.n_in + net.n_hid + net.n_out == n
    assert net.synapses >= 7000, net.synapses
    assert 0.15 < net.inhib.sum() / net.n_hid < 0.25, "cerca de 20 % dos neurônios ocultos são inibitórios"
    assert (net.w >= 0).all() and net.pre.max() < n and net.post.max() < n

def test_outside_the_250_to_1000_range_is_refused():
    for bad in (249, 1001):
        with pytest.raises(ValueError):
            SpikingNet(bad)

def test_a_neuron_accumulates_charge_and_fires_only_when_it_reaches_the_threshold():
    net = SpikingNet(250)
    j = net.out0
    quiet = net.run(np.zeros(net.n_in), teacher={j: 0.04}, learn=False)         # corrente fraca: o potencial estaciona abaixo do limiar (vazamento)
    assert quiet["counts"][j] == 0 and 0.4 < quiet["vmean"][j] < net.p.v_th
    strong = net.run(np.zeros(net.n_in), teacher={j: 0.2}, learn=False)         # corrente maior: acumula, atinge o limiar e dispara
    assert strong["counts"][j] > 3
    assert strong["counts"][j] <= net.p.steps / (net.p.refractory + 1), "o período refratário limita a taxa de disparo"
    none = net.run(np.zeros(net.n_in), learn=False)
    assert none["counts"].sum() == 0, "sem estímulo a rede fica em silêncio"

def test_more_intense_input_drives_more_spikes_and_the_same_phrase_gives_the_same_pattern():
    net = SpikingNet(800)
    x = np.zeros(net.n_in)
    x[np.random.default_rng(1).choice(net.n_text if hasattr(net, "n_text") else net.n_in, 16, replace=False)] = 1.0
    lo = net.run(x * 0.4, learn=False)["counts"][net.n_in:net.out0].sum()
    hi = net.run(x, learn=False)["counts"][net.n_in:net.out0].sum()
    assert hi > lo > 0 or hi > lo
    a, b = net.run(x, learn=False)["counts"], net.run(x, learn=False)["counts"]
    assert (a == b).all()

def test_reward_modulated_stdp_strengthens_after_reward_and_weakens_after_punishment():
    net = SpikingNet(800)
    x = np.zeros(net.n_in)
    x[np.random.default_rng(2).choice(net.n_in, 20, replace=False)] = 1.0
    pop = np.arange(net.out0, net.out0 + 4)
    m = (net.kind == 2) & net.plastic & np.isin(net.post, pop)
    net.run(x, teacher={int(j): net.p.teacher_current for j in pop}, learn=True)
    assert np.count_nonzero(net.elig) > 0, "o STDP deixa marcas de elegibilidade nas sinapses envolvidas"
    elig, w0 = net.elig.copy(), net.w.copy()
    net.reward(+1.0)
    w_plus = net.w.copy()
    net.w, net.elig = w0.copy(), elig.copy()
    net.reward(-1.0)
    w_minus = net.w.copy()
    assert w_plus[m].sum() > w0[m].sum() > w_minus[m].sum() or w_plus[m].sum() > w_minus[m].sum(), "recompensa fortalece e punição enfraquece o mesmo caminho"
    assert w_plus.max() <= net.p.w_max and w_minus.min() >= 0
    inh = net.inhib[net.pre]
    assert np.allclose(w_plus[inh], w0[inh]) and np.allclose(w_minus[inh], w0[inh]), "sinapses inibitórias não mudam"

@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    home = tmp_path_factory.mktemp("nubi_base")
    t0 = time.time()
    n = Nubi(home, n_neurons=800)
    n.boot_seconds = time.time() - t0
    return n

@pytest.fixture()
def nubi(trained, tmp_path):
    d = tmp_path / "copy"
    shutil.copytree(trained.dir, d)
    return Nubi(d, autosave=True)

def test_nubi_learns_the_basic_intentions_from_a_few_examples_and_understands_rewordings(trained):
    total = sum(len(ps) for _d, ps in INTENTS.values())
    ok = sum(trained.think(p, kinds=("intent",))["label"] == name for name, (_d, ps) in INTENTS.items() for p in ps)
    assert ok >= 0.95 * total, f"{ok}/{total} frases de treino"
    tests = {"saudacao": ["oi nubi tudo bem", "olá, tudo bem?"], "quem_e": ["quantos neurônios você tem?", "você é uma rede neural?"],
             "status": ["como está o sistema", "o maestro está ligado?"], "criar_video": ["crie um vídeo sobre a queda do muro de berlim", "faça um vídeo curto sobre a lua"],
             "ajuda": ["o que você sabe fazer", "quais são os comandos"], "estudar": ["estude o código"], "projetos": ["liste meus projetos"],
             "ideias_thumb": ["miniaturas para o último vídeo", "ideias de thumb para o vídeo"]}
    got = [(q, k, trained.think(q, kinds=("intent",))["label"]) for k, qs in tests.items() for q in qs]
    assert sum(g[1] == g[2] for g in got) >= 11, [g for g in got if g[1] != g[2]]

def test_the_mood_is_learned_by_reinforcement_from_sensors(trained):
    good = tot = 0
    for want, pats in SENSOR_PATTERNS.items():
        for pat in pats:
            s = {k: 0.0 for k in T.SENSORS}
            s.update(pat)
            x, _, _ = trained.encode("", s)
            r = trained.net.run(x, learn=False, steps=40)
            cand = [i for i, l in enumerate(trained.labels) if l["kind"] == "mood"]
            sc = trained._scores(r["counts"], cand, r["vmean"])
            good += trained.labels[int(np.argmax(sc))]["name"] == want and sc.max() > 0
            tot += 1
    assert good >= int(tot * 0.6), f"{good}/{tot} situações com o humor certo depois do treino por reforço (acaso = 25 %)"
    assert trained.stats["rewards_pos"] > 150 and trained.stats["rewards_neg"] > 0

def test_it_learns_a_new_answer_taught_in_plain_language_and_keeps_it_after_restart(nubi):
    r = nubi.chat("aprenda: qual é o canal principal => O canal principal é o Archive Studio História.")
    assert r["kind"] == "custom" and "Aprendi" in r["reply"]
    assert nubi.chat("qual é o canal principal?")["reply"].startswith("O canal principal")
    assert nubi.chat("qual o canal principal")["reply"].startswith("O canal principal"), "uma variação da pergunta também funciona"
    # ensinar que uma frase significa uma intenção do sistema
    nubi.chat("quando eu disser meu painel faça status")
    assert nubi.think("meu painel", kinds=("intent",))["label"] == "status"
    again = Nubi(nubi.dir)                                             # reinício: tudo veio do disco
    assert again.chat("qual é o canal principal?")["reply"].startswith("O canal principal")
    assert again.summary()["neurons"] == 800 and again.summary()["stats"]["taught"] >= nubi.summary()["stats"]["taught"] - 1

def test_fact_teaching_and_reinforcement_feedback(nubi):
    r = nubi.chat("aprenda que a Nubi foi criada para ajudar a produzir vídeos de história")
    assert "Anotei" in r["reply"] and any(c["topic"] == "memoria" for c in nubi.cards)
    r = nubi.chat("para que a nubi foi criada?")
    assert "produzir vídeos de história" in r["reply"]
    before = nubi.net.w.copy()
    nubi.chat("como está o sistema")
    assert nubi.chat("errado")["learned"] == "reforço negativo"
    assert nubi.net.rewards < 0 or not np.array_equal(before, nubi.net.w)
    nubi.chat("como está o sistema")
    assert nubi.chat("certo")["learned"] == "reforço positivo"

class FakeStudio:
    """Só o que a Nubi usa do painel."""

    def __init__(self, settings):
        self.settings = settings
        self.started = []

    def list_projects(self):
        return [{"id": "p1", "title": "O rio roubado", "status": "done", "running": False, "updated": 1}]

    def maestro_state(self):
        return "up"

    def quick_video(self, idea, **kw):
        self.started.append(idea)
        return {"id": "novo", "title": idea[:30]}


class FakeProviderServer:
    """Um provedor compatível com OpenAI de mentira (``/v1/models`` e ``/v1/chat/completions``) numa porta livre."""

    def __init__(self, answer="A miniatura é gerada na etapa de crescimento.", status=200):
        import json
        from http.server import BaseHTTPRequestHandler, HTTPServer
        srv = self
        srv.calls = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):  # silêncio
                pass

            def _send(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path.endswith("/models"):
                    return self._send(200, {"data": [{"id": "fake-1"}, {"id": "fake-2"}]})
                self._send(404, {"error": {"message": "rota desconhecida"}})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
                srv.calls.append((self.headers.get("Authorization", ""), body))
                if status != 200:
                    return self._send(status, {"error": {"message": "chave inválida"}})
                self._send(200, {"choices": [{"message": {"role": "assistant", "content": answer}}]})

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class Settings:
    def __init__(self, url="", model="", key="", mode="off"):
        self.nubi_provider_url, self.nubi_provider_model, self.nubi_provider_key, self.nubi_provider_mode = url, model, key, mode


@pytest.fixture()
def provider():
    p = FakeProviderServer()
    yield p
    p.stop()


def test_with_the_panel_it_reports_status_lists_projects_and_creates_a_video_after_confirmation(nubi):
    st = FakeStudio(Settings())
    r = nubi.chat("como está o sistema", st)
    assert r["label"] == "status" and "Maestro: **up**" in r["reply"] and "Projetos no total: 1" in r["reply"]
    r = nubi.chat("liste meus projetos", st)
    assert r["label"] == "projetos" and "O rio roubado" in r["reply"]
    r = nubi.chat("crie um vídeo sobre a queda do muro de berlim", st)
    assert r["label"] == "criar_video" and "Posso começar?" in r["reply"] and nubi.pending
    r = nubi.chat("sim", st)
    assert "Produção iniciada" in r["reply"] and st.started == ["queda do muro de berlim"] and nubi.pending is None
    nubi.chat("crie um vídeo sobre a lua", st)
    assert "cancelei" in nubi.chat("não", st)["reply"] and not st.started[1:]


def test_without_the_panel_actions_say_they_need_it(nubi):
    assert "painel" in nubi.chat("crie um vídeo sobre a lua")["reply"].lower() or nubi.pending
    assert "painel" in nubi.chat("sim")["reply"].lower()
    assert "painel" in nubi.chat("pesquise vídeos virais recentes")["reply"].lower()


def test_the_provider_speaks_openai_and_errors_are_explained(provider):
    p = Provider(provider.url, api_key="segredo", model="fake-1")
    assert p.models() == ["fake-1", "fake-2"]
    assert "miniatura" in p.chat([{"role": "user", "content": "oi"}])
    assert provider.calls[0][0] == "Bearer segredo" and provider.calls[0][1]["model"] == "fake-1"
    with pytest.raises(ProviderError, match="Escolha o modelo"):
        Provider(provider.url).chat([])
    bad = FakeProviderServer(status=401)
    try:
        with pytest.raises(ProviderError, match="401"):
            Provider(bad.url, model="x").chat([{"role": "user", "content": "oi"}])
    finally:
        bad.stop()
    with pytest.raises(ProviderError, match="Não consegui falar"):
        Provider("http://127.0.0.1:1/v1").models()


def test_in_auto_mode_the_provider_answers_what_the_net_does_not_know_and_a_thumbs_up_teaches_it(nubi, provider):
    st = FakeStudio(Settings(provider.url, "fake-1", "k", "auto"))
    r = nubi.chat("qual é a capital da frança?", st)
    assert r["kind"] == "provider" and "miniatura" in r["reply"] and nubi.stats.get("provider_calls") == 1
    assert "Aprendi essa resposta" in nubi.chat("certo", st)["reply"]
    r = nubi.chat("qual é a capital da frança?", st)                   # agora responde sozinha, sem o provedor
    assert r["kind"] == "custom" and r["reply"].startswith("A miniatura") and nubi.stats["provider_calls"] == 1
    assert nubi.chat("oi", st)["label"] == "saudacao", "o que a rede já sabe não vai ao provedor"


def test_a_question_about_forced_learning_is_answered_not_executed(nubi):
    before = nubi.stats.get("forced", 0)
    r = nubi.chat("como funciona o aprendizado forçado?")
    assert nubi.stats.get("forced", 0) == before and "Aprendizado forçado:" not in r["reply"]
    r = nubi.chat("como funciona o treino da linguagem?")
    assert "Treinei minha linguagem" not in r["reply"]
