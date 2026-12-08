"""Controle de apps: abrir, fechar, ver, clicar, digitar, macros e as travas de segurança (no backend simulado)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from nubi import apps as AP
from nubi.actions import converse
from nubi.brain import Nubi

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def brain(tmp_path):
    shutil.copytree(ROOT / "cerebro", tmp_path / "nb")
    return Nubi(tmp_path / "nb", autosave=False)


def say(n, t):
    return converse(n, t)["reply"]


def test_parse_recognizes_commands_and_ignores_chat():
    assert AP.parse("abra a calculadora")[:2] == ("abrir", "calculadora")
    assert AP.parse("Feche o bloco de notas")[:2] == ("fechar", "bloco de notas")
    assert AP.parse("clique em OK")[:2] == ("clicar", "ok")
    assert AP.parse("digite: Olá Mundo")[:2] == ("digitar", "Olá Mundo")                       # a caixa do texto é preservada
    assert AP.parse("para tudo")[0] == "parar" and AP.parse("o que está na tela")[0] == "ver"
    assert AP.parse("liste meus projetos") is None and AP.parse("oi tudo bem") is None and AP.parse("como funciona o aprendizado") is None


def test_open_verify_use_and_close_the_calculator(brain):
    assert "conferi: está na lista" in say(brain, "abra a calculadora")
    for k in ("7", "+", "8"):
        say(brain, f"clique em {k}")
    assert "«15»" in say(brain, "clique em =")
    assert "Calculadora" in say(brain, "o que está na tela") and "0 1 2 3" in say(brain, "analisar")
    assert "não está mais aberto" in say(brain, "feche a calculadora")
    assert brain.prefs["apps"]["habilidade"]["calculadora"] == [2, 2]                           # abrir + fechar, os dois conferidos


def test_types_into_notepad_and_checks_that_it_appeared(brain):
    say(brain, "abra o bloco de notas")
    assert "o texto apareceu" in say(brain, "digite: Olá mundo")
    assert "Olá mundo" in say(brain, "o que você vê")


def test_typo_in_command_is_still_understood_and_nicknames_are_learned(brain):
    assert "Abri «calculadora»" in say(brain, "abra a calculadra")
    assert "Abri «bloco de notas»" in say(brain, "abra o notepad")
    assert brain.prefs["apps"]["apelidos"].get("notepad") == "bloco de notas"


def test_unknown_app_is_refused_with_options(brain):
    r = say(brain, "abra o programa xyz")
    assert "Não conheço o app" in r and "calculadora" in r


def test_emergency_stop_blocks_everything_until_resumed(brain):
    say(brain, "abra a calculadora")
    assert "Parei" in say(brain, "para tudo")
    assert "Estou parada" in say(brain, "abra o navegador") and "navegador" not in brain._apps_sim.abertos
    assert "voltar a controlar" in say(brain, "pode retomar")
    assert "Abri" in say(brain, "abra o navegador")


def test_never_clicks_or_types_on_login_screens(brain):
    say(brain, "abra o bloco de notas")
    brain._apps_sim.abertos["bloco de notas"]["titulo"] = "Login — digite sua senha"
    r = say(brain, "digite: 1234")
    assert "login" in r.lower() and brain._apps_sim.abertos["bloco de notas"]["texto"] == ""
    assert "login" in say(brain, "clique em Salvar").lower()
    assert brain.prefs["apps"]["log"][-1]["ok"] is False


def test_macros_run_with_step_limit_and_stop_on_failure(brain):
    assert "guardada com 6 passos" in say(brain, "aprenda macro soma: abrir calculadora; clicar 2; clicar +; clicar 3; clicar =; ver")
    r = say(brain, "rode macro soma")
    assert "«5»" in r and r.count("\n") >= 5
    assert "Só aceito passos" in say(brain, "aprenda macro mau: abrir calculadora; ativar modo real")
    assert "1 a 20 passos" in say(brain, "aprenda macro longa: " + "; ".join(["ver"] * 25))
    say(brain, "aprenda macro quebra: abrir calculadora; clicar Z; clicar 1")
    assert "Parei aqui" in say(brain, "rode macro quebra")


def test_real_mode_needs_a_screen_and_asks_for_confirmation(brain):
    r = say(brain, "ativar modo real")
    assert "Não consigo ligar o modo real" in r and brain.prefs["apps"]["modo"] == "simulado"        # container sem monitor: fica no seguro
    brain.prefs["apps"]["modo"] = "real"                                                            # simula já estar no modo real para testar a confirmação
    c = AP.Controle(brain)
    c.backend = brain._apps_sim                                                                     # sem mexer no computador de verdade
    res = c.executar("fechar", "calculadora")
    assert "Confirma?" in res["reply"] and res["confirmar"] == ["fechar", "calculadora", ""]
    brain.prefs["apps"]["modo"] = "simulado"


def test_real_backend_diagnostic_reports_what_is_missing(brain):
    d = AP.RealBackend.diagnostico()
    assert {"pyautogui", "mss", "pytesseract", "tesseract", "tela", "apps"} <= set(d)
    if not d["tela"]:                                                                             # servidor sem monitor: o diagnóstico explica o que instalar
        assert "pip install pyautogui" in say(brain, "diagnóstico do computador")


def test_action_log_is_written_and_calculator_never_uses_eval():
    assert AP._calcular("2+3*4") == "14" and AP._calcular("__import__('os')") == "erro" and AP._calcular("1/0") == "erro"


def test_log_file_is_written(brain):
    say(brain, "abra a calculadora")
    lines = (Path(brain.dir) / "acoes.log").read_text(encoding="utf-8").strip().splitlines()
    assert json.loads(lines[-1])["acao"] == "abrir"


def test_allowlist_commands(brain):
    assert "posso controlar «calculadora»" in say(brain, "permitir calculadora")
    assert "calculadora" in brain.prefs["apps"]["permitidos"]
    say(brain, "revogar calculadora")
    assert "calculadora" not in brain.prefs["apps"]["permitidos"]
