"""Voz, audição e visão (com reconhecimento de rosto opt-in): tudo testado com aparelhos de mentira, sem câmera nem microfone reais."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from nubi import sentidos as SN
from nubi.actions import converse
from nubi.brain import Nubi

ROOT = Path(__file__).resolve().parents[1]


def _face(seed, size=120):
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / size
    g = np.zeros((size, size))
    for _ in range(6):
        cx, cy, s, a = r.uniform(0.2, 0.8), r.uniform(0.2, 0.8), r.uniform(0.04, 0.15), r.uniform(-1, 1)
        g += a * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s)))
    g = (g - g.min()) / (g.max() - g.min())
    return np.stack([g * 255, g * 230, g * 210], axis=2), r.normal(0, 0.03, (size, size)) * 255


def _shot(person, seed, light=1.0):
    base, tex = person
    r = np.random.default_rng(seed)
    return np.clip((base + tex[..., None]) * light + r.normal(0, 6, base.shape), 0, 255).astype(np.uint8)


class FakeCamera:
    def __init__(self, frames):
        self.frames, self.calls = list(frames), 0

    def capturar(self):
        self.calls += 1
        return self.frames[min(self.calls - 1, len(self.frames) - 1)]


class FakeVoz:
    def __init__(self, ok=True):
        self.ok, self.dito = ok, []

    def disponivel(self):
        return self.ok

    def falar(self, t):
        if not self.ok:
            return False
        self.dito.append(t)
        return True


class FakeOuvido:
    def ouvir(self, segundos=6.0):
        return "liste meus projetos"


@pytest.fixture()
def brain(tmp_path):
    shutil.copytree(ROOT / "cerebro", tmp_path / "nb")
    return Nubi(tmp_path / "nb", autosave=False)


def sentidos(brain, **kw):
    s = brain._sentidos = SN.Sentidos(brain, **kw)
    s.detector = lambda img: [(0, 0, img.shape[1], img.shape[0])]          # o rosto ocupa a imagem inteira (substitui o OpenCV)
    return s


def say(n, t):
    return converse(n, t)["reply"]


def test_parse_commands_and_ignores_chat():
    assert SN.parse("ativar voz")[0] == "voz_on" and SN.parse("me ouça")[0] == "ouvir" and SN.parse("quem sou eu?")[0] == "quem"
    assert SN.parse("cadastre meu rosto como Felipe") == ("cadastrar", "Felipe")
    assert SN.parse("diga em voz alta: olá!") == ("dizer", "olá!")
    assert SN.parse("esqueça meu rosto")[0] == "esquecer"
    assert SN.parse("liste meus projetos") is None and SN.parse("oi") is None and SN.parse("como funciona a câmera do celular") is None


def test_face_descriptor_separates_people():
    people = [_face(i) for i in range(6)]
    emb = {i: [SN.embedding(_shot(people[i], 100 + k, 0.85 + 0.15 * k)) for k in range(3)] for i in range(6)}
    same = [float(emb[i][a] @ emb[i][b]) for i in range(6) for a in range(3) for b in range(3) if a != b]
    diff = [float(emb[i][a] @ emb[j][b]) for i in range(6) for j in range(6) if i != j for a in range(3) for b in range(3)]
    assert np.mean(same) > np.mean(diff) + 0.08
    assert np.allclose(np.linalg.norm(emb[0][0]), 1.0)


def test_voice_speaks_replies_only_when_on(brain):
    voz = FakeVoz()
    s = sentidos(brain, voz=voz)
    say(brain, "oi")
    assert voz.dito == []                                              # voz desligada por padrão
    assert "Voz ligada" in say(brain, "ativar voz")
    say(brain, "oi")
    import time
    for _ in range(50):
        if voz.dito:
            break
        time.sleep(0.02)
    assert voz.dito and "Nubi" in voz.dito[-1] and "🧠" not in voz.dito[-1] and len(voz.dito[-1]) <= 300
    say(brain, "desativar voz")
    n_antes = len(voz.dito)
    say(brain, "oi")
    time.sleep(0.1)
    assert len(voz.dito) == n_antes
    assert s.p["voz"] is False


def test_without_a_synthesizer_it_says_what_is_missing(brain):
    sentidos(brain, voz=FakeVoz(ok=False))
    assert "pyttsx3" in say(brain, "ativar voz")
    assert "Não consigo falar" in say(brain, "diga em voz alta: oi")


def test_hearing_feeds_what_was_heard_into_the_conversation(brain):
    sentidos(brain, ouvido=FakeOuvido())
    out = say(brain, "me ouça")
    assert "Ouvi: «liste meus projetos»" in out and "projetos" in out.lower()


def test_hearing_unavailable_is_explained(brain):
    s = sentidos(brain)
    s.ouvido = None
    assert "sounddevice" in say(brain, "me ouça")


def test_camera_is_off_until_you_allow_and_never_stores_images(brain, tmp_path):
    cam = FakeCamera([_shot(_face(1), 1)])
    sentidos(brain, camera=cam)
    assert "desligada" in say(brain, "olhe a câmera") and cam.calls == 0
    assert "autorizada" in say(brain, "ativar câmera")
    assert "1 rosto" in say(brain, "olhe a câmera") and cam.calls == 1
    assert "desligada" in say(brain, "desligue a câmera")
    assert not list(Path(brain.dir).glob("*.png")) and not list(Path(brain.dir).glob("*.jpg"))


def test_face_recognition_needs_consent_then_recognizes_and_forgets(brain):
    dono, outro = _face(11), _face(12)
    cam = FakeCamera([_shot(dono, 1), _shot(dono, 2), _shot(dono, 3)])
    s = sentidos(brain, camera=cam)
    say(brain, "ativar câmera")
    assert "autorização explícita" in say(brain, "cadastre meu rosto como Felipe")
    assert not (Path(brain.dir) / "rostos.npz").exists()
    assert "Autorização registrada" in say(brain, "autorizo reconhecer meu rosto")
    assert "guardei seu rosto como um vetor" in say(brain, "cadastre meu rosto como Felipe")
    assert (Path(brain.dir) / "rostos.npz").exists()
    cam.frames, cam.calls = [_shot(dono, 50, 0.9)], 0
    assert "parece o(a) **Felipe**" in say(brain, "quem sou eu?")
    cam.frames, cam.calls = [_shot(outro, 51)], 0
    assert "não reconheço" in say(brain, "quem sou eu?")
    assert "Apaguei 1 rosto" in say(brain, "esqueça meu rosto")
    assert not (Path(brain.dir) / "rostos.npz").exists() and s.p["rosto_consentido"] is False
    assert "autorização explícita" in say(brain, "quem sou eu?")


def test_registration_needs_exactly_one_face(brain):
    s = sentidos(brain, camera=FakeCamera([_shot(_face(3), 1)]))
    s.detector = lambda img: [(0, 0, 10, 10), (20, 20, 10, 10)]
    say(brain, "ativar câmera")
    say(brain, "autorizo reconhecer meu rosto")
    assert "exatamente um rosto" in say(brain, "cadastre meu rosto como Ana")
    assert not s.rostos.dados


def test_diagnostic_lists_what_is_there_and_what_is_missing(brain):
    sentidos(brain)
    out = say(brain, "diagnóstico dos sentidos")
    assert "Voz:" in out and "Audição:" in out and "Câmera:" in out and "Tudo local" in out
