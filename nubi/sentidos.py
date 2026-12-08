"""Sentidos da Nubi: voz (falar), audição (ouvir) e visão (câmera), com reconhecimento de rosto OPCIONAL.

Princípios de privacidade (regras fixas, não aprendidas):

* Tudo é local: áudio e imagem nunca saem do seu computador (nenhum envio para provedor).
* Microfone e câmera ficam **desligados**. Só captura quando você pede («me ouça», «olhe a câmera», «quem sou eu?»), uma vez, e solta o aparelho logo depois.
  Não há gravação em segundo plano.
* Nenhuma imagem ou áudio é guardado. Do rosto, só se guarda um vetor numérico (não dá para reconstruir a foto), e **somente** depois de você autorizar
  («autorizo reconhecer meu rosto») e pedir («cadastre meu rosto como Felipe»). «Esqueça meu rosto» apaga tudo e revoga a autorização.
* O reconhecimento é um **palpite com limiar**, não uma prova: ela diz «parece o Felipe (87%)» ou «não reconheço». Nunca usa isso para liberar nada.

Dependências opcionais (cada sentido liga sozinho quando a biblioteca existe): voz ``pyttsx3`` ou ``espeak-ng`` (``say`` no macOS); audição ``sounddevice`` + ``faster-whisper``;
visão ``opencv-python`` (detecção de rostos) e, para um reconhecimento de rosto melhor, ``face_recognition``. Sem elas, a Nubi diz exatamente o que falta.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np

from . import text as T

SIM_MIN = 0.70            # semelhança mínima (cosseno) para dizer «parece ser…» no vetor simples (LBP); o face_recognition usa distância própria
FRAMES_CADASTRO = 3


# ------------------------------------------------------------------ voz
class Voz:
    nome = "voz"

    def __init__(self):
        self.engine = None
        try:
            import pyttsx3
            self.engine = ("pyttsx3", pyttsx3.init())
        except Exception:  # noqa: BLE001
            for exe in ("espeak-ng", "espeak", "say"):
                if shutil.which(exe):
                    self.engine = (exe, None)
                    break

    def disponivel(self) -> bool:
        return self.engine is not None

    def falar(self, texto: str) -> bool:
        if not self.engine or not texto.strip():
            return False
        kind, eng = self.engine
        try:
            if kind == "pyttsx3":
                eng.say(texto)
                eng.runAndWait()
            elif kind == "say":
                subprocess.run(["say", texto], check=False, timeout=60)
            else:
                subprocess.run([kind, "-v", "pt-br", texto], check=False, timeout=60, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except Exception:  # noqa: BLE001
            return False


# ------------------------------------------------------------------ audição
class Ouvido:
    nome = "ouvido"

    def __init__(self, modelo: str = "base"):
        self.modelo, self._wm = modelo, None

    @staticmethod
    def disponivel() -> bool:
        try:
            import sounddevice  # noqa: F401
            import faster_whisper  # noqa: F401
            return True
        except Exception:  # noqa: BLE001
            return False

    def ouvir(self, segundos: float = 6.0) -> str | None:
        """Grava UMA vez (``segundos``) e transcreve em português. Devolve o texto ou None."""
        import sounddevice as sd
        from faster_whisper import WhisperModel
        audio = sd.rec(int(segundos * 16000), samplerate=16000, channels=1, dtype="float32")
        sd.wait()
        if self._wm is None:
            self._wm = WhisperModel(self.modelo, device="cpu", compute_type="int8")
        segs, _ = self._wm.transcribe(audio[:, 0], language="pt", vad_filter=True)
        txt = " ".join(s.text.strip() for s in segs).strip()
        return txt or None


# ------------------------------------------------------------------ visão
class Camera:
    nome = "camera"

    @staticmethod
    def disponivel() -> bool:
        try:
            import cv2  # noqa: F401
            return True
        except Exception:  # noqa: BLE001
            return False

    def capturar(self) -> np.ndarray | None:
        """Um quadro RGB (uint8, HxWx3) e solta a câmera logo em seguida."""
        import cv2
        cap = cv2.VideoCapture(0)
        try:
            ok, frame = cap.read()
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None
        finally:
            cap.release()


def detectar_rostos(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Caixas (x, y, largura, altura) dos rostos. Precisa do OpenCV; sem ele devolve lista vazia (e o chamador avisa)."""
    try:
        import cv2
    except Exception:  # noqa: BLE001
        return []
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return [tuple(int(v) for v in b) for b in det.detectMultiScale(g, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))]


def _gray(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32).mean(axis=2) if img.ndim == 3 else img.astype(np.float32)


def _resize(g: np.ndarray, size: int) -> np.ndarray:
    ys = np.linspace(0, g.shape[0] - 1, size).astype(int)
    xs = np.linspace(0, g.shape[1] - 1, size).astype(int)
    return g[np.ix_(ys, xs)]


def embedding(img: np.ndarray, box: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Vetor do rosto (norma 1). Usa ``face_recognition`` se existir; senão um descritor LBP em grade 4×4 (simples, local e sem rede neural pesada:
    funciona para um dono em luz parecida, mas é fraco com mudança forte de luz ou ângulo — por isso o limiar é conservador)."""
    if box is not None:
        x, y, w, h = box
        img = img[max(0, y):y + h, max(0, x):x + w]
    try:
        import face_recognition
        enc = face_recognition.face_encodings(np.ascontiguousarray(img))
        if enc:
            v = np.asarray(enc[0], dtype=np.float32)
            return v / (np.linalg.norm(v) + 1e-9)
    except Exception:  # noqa: BLE001
        pass
    g = _resize(_gray(img), 66)
    c = g[1:-1, 1:-1]
    code = np.zeros_like(c, dtype=np.uint8)
    for k, (dy, dx) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]):
        code |= ((g[1 + dy:65 + dy, 1 + dx:65 + dx] >= c).astype(np.uint8) << k)
    feats = []
    for i in range(4):
        for j in range(4):
            blk = code[i * 16:(i + 1) * 16, j * 16:(j + 1) * 16]
            feats.append(np.bincount(blk.ravel(), minlength=256).astype(np.float32))
    v = np.sqrt(np.concatenate(feats))                                  # raiz: histogramas ficam mais estáveis
    return v / (np.linalg.norm(v) + 1e-9)


class Rostos:
    """Rostos cadastrados com consentimento, guardados só como vetores em ``<home>/rostos.npz``."""

    def __init__(self, home: Path):
        self.path = Path(home) / "rostos.npz"
        self.dados: dict[str, np.ndarray] = {}
        if self.path.exists():
            z = np.load(self.path, allow_pickle=False)
            self.dados = {k: z[k] for k in z.files}

    def _salvar(self) -> None:
        if not self.dados:
            self.path.unlink(missing_ok=True)
            return
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **self.dados)
        tmp.replace(self.path)

    def cadastrar(self, nome: str, vetores: list[np.ndarray]) -> None:
        old = self.dados.get(nome)
        novo = np.stack(vetores)
        self.dados[nome] = novo if old is None else np.concatenate([old, novo])[-12:]
        self._salvar()

    def reconhecer(self, v: np.ndarray) -> tuple[str | None, float]:
        best, sim = None, -1.0
        for nome, vs in self.dados.items():
            s = float((vs @ v).max())
            if s > sim:
                best, sim = nome, s
        return (best, sim) if best is not None and sim >= SIM_MIN else (None, max(sim, 0.0))

    def esquecer(self) -> int:
        n = len(self.dados)
        self.dados = {}
        self._salvar()
        return n


# ------------------------------------------------------------------ comandos
CMDS = [
    ("diagnostico", re.compile(r"\b(diagnostico dos? sentidos|o que (?:voce )?(?:consegue|pode) (?:ouvir|falar|ver)|testar? (?:a )?(?:voz|camera|microfone))\b")),
    ("voz_on", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:ativar|ative|ligar|ligue|pode usar|use) (?:a |sua )?voz\b|^\s*(?:nubi[,:]?\s*)?(?:fale|fala) (?:em voz alta|comigo)\b")),
    ("voz_off", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:desativar|desative|desligar|desligue|pare de usar) (?:a |sua )?voz\b|^\s*(?:nubi[,:]?\s*)?(?:fique|fica) (?:quieta|calada)\b")),
    ("dizer", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:diga|fale|fala) em voz alta\s*:?\s*(.+)$", re.S)),
    ("ouvir", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:me ouca|me escute|ouca|escute|pode me ouvir|ouvir)\s*[.!?]?\s*$")),
    ("cam_on", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:ativar|ative|ligar|ligue|pode usar|use) (?:a )?camera\b")),
    ("cam_off", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:desativar|desative|desligar|desligue|revogar|revogue) (?:a )?camera\b")),
    ("olhar", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:olhe|olha|olhar|veja|ve) (?:a |pela )?camera\b|\bo que (?:voce )?ve (?:na|pela) camera\b")),
    ("consentir", re.compile(r"\b(?:autorizo|eu autorizo|permito|eu permito) (?:voce )?(?:a )?(?:reconhecer|reconhecimento d[eo]) (?:o )?(?:meu )?rosto\b|\bautorizo o reconhecimento facial\b")),
    ("cadastrar", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:cadastre|cadastrar|guarde|guardar|memorize|aprenda) (?:o )?meu rosto(?: como (.+?))?\s*$")),
    ("quem", re.compile(r"\b(quem sou eu|me reconhece|me reconheca|sabe quem eu sou|quem e voce olhando)\b")),
    ("esquecer", re.compile(r"\b(esqueca meu rosto|apague meu rosto|apague (?:os )?rostos|delete meu rosto|esquecer rostos|revogo o reconhecimento)\b")),
]


def parse(text: str) -> tuple[str, str] | None:
    t = T.norm(text)
    for name, rx in CMDS:
        m = rx.search(t) if name in ("diagnostico", "consentir", "quem", "esquecer") else rx.match(t)
        if m:
            if name == "dizer":
                return name, re.sub(r"^\s*(?:nubi[,:]?\s*)?(?:diga|fale|fala) em voz alta\s*:?\s*", "", text.strip(), flags=re.I)
            if name == "cadastrar":
                nome = re.search(r"como\s+(.+?)\s*$", text.strip(), flags=re.I)
                return name, nome.group(1).strip(" .") if nome else ""
            return name, ""
    return None


class Sentidos:
    def __init__(self, n, voz=None, ouvido=None, camera=None):
        self.n = n
        s = n.prefs.setdefault("sentidos", {})
        s.setdefault("voz", False)
        s.setdefault("camera", False)
        s.setdefault("rosto_consentido", False)
        s.setdefault("dono", "")
        self.p = s
        self.voz = voz or Voz()
        self.ouvido = ouvido or (Ouvido() if Ouvido.disponivel() else None)
        self.camera = camera or (Camera() if Camera.disponivel() else None)
        self.rostos = Rostos(n.dir)
        self.detector = detectar_rostos

    def diagnostico(self) -> str:
        v = "sim" if self.voz.disponivel() else "não (instale `pip install pyttsx3` ou o programa espeak-ng)"
        o = "sim" if self.ouvido else "não (`pip install sounddevice faster-whisper`)"
        c = "sim" if self.camera else "não (`pip install opencv-python`)"
        try:
            import face_recognition  # noqa: F401
            fr = "face_recognition (bom)"
        except Exception:  # noqa: BLE001
            fr = "descritor simples LBP (funciona para um dono em luz parecida; para qualidade melhor: `pip install face_recognition`)"
        return (f"Voz: {v}. Audição: {o}. Câmera: {c}.\nReconhecimento de rosto: {fr}.\n"
                f"Agora: voz {'ligada' if self.p['voz'] else 'desligada'}, câmera {'autorizada' if self.p['camera'] else 'desligada'}, "
                f"rosto {'autorizado' if self.p['rosto_consentido'] else 'não autorizado'}, rostos guardados: {', '.join(self.rostos.dados) or 'nenhum'}.\n"
                "Tudo local; só uso o microfone/câmera quando você pede, uma vez, e não guardo áudio nem imagem.")

    def _quadro(self):
        if not self.p["camera"]:
            return None, "A câmera está desligada. Diga «ativar câmera» para eu poder olhar quando você pedir."
        if not self.camera:
            return None, "Não tenho acesso a uma câmera aqui (falta `pip install opencv-python` ou não há câmera)."
        img = self.camera.capturar()
        if img is None:
            return None, "Não consegui capturar a imagem da câmera (ela está em uso ou desconectada?)."
        return img, ""

    def executar(self, cmd: str, arg: str = "") -> dict:
        p = self.p
        if cmd == "diagnostico":
            return {"reply": self.diagnostico(), "ok": True}
        if cmd == "voz_on":
            p["voz"] = True
            return {"reply": "Voz ligada: vou falar as respostas em voz alta." + ("" if self.voz.disponivel() else " (Mas aqui não tenho um sintetizador: instale `pyttsx3` ou `espeak-ng`.)"), "ok": self.voz.disponivel()}
        if cmd == "voz_off":
            p["voz"] = False
            return {"reply": "Ok, fico só no texto.", "ok": True}
        if cmd == "dizer":
            ok = self.voz.falar(arg)
            return {"reply": "Falei." if ok else "Não consigo falar aqui (sem sintetizador de voz). Instale `pyttsx3` ou `espeak-ng`.", "ok": ok}
        if cmd == "ouvir":
            if not self.ouvido:
                return {"reply": "Não consigo ouvir aqui: falta microfone ou `pip install sounddevice faster-whisper`.", "ok": False}
            try:
                txt = self.ouvido.ouvir()
            except Exception as e:  # noqa: BLE001
                return {"reply": f"Não consegui usar o microfone: {e}", "ok": False}
            if not txt:
                return {"reply": "Não ouvi nada que desse para entender. Tente de novo mais perto do microfone.", "ok": False}
            return {"reply": f"Ouvi: «{txt}»", "ok": True, "ouvido": txt}
        if cmd == "cam_on":
            p["camera"] = True
            return {"reply": "Câmera autorizada. Só olho quando você pedir («olhe a câmera», «quem sou eu?») e não guardo imagens. Para desligar: «desligue a câmera».", "ok": True}
        if cmd == "cam_off":
            p["camera"] = False
            return {"reply": "Câmera desligada.", "ok": True}
        if cmd == "olhar":
            img, err = self._quadro()
            if img is None:
                return {"reply": err, "ok": False}
            caixas = self.detector(img)
            claro = float(_gray(img).mean()) / 255
            luz = "escuro" if claro < 0.25 else "claro" if claro > 0.7 else "com luz normal"
            if not caixas and not Camera.disponivel() and self.detector is detectar_rostos:
                return {"reply": f"Vejo uma imagem {luz}, mas sem OpenCV não sei achar rostos.", "ok": True}
            return {"reply": f"Vejo uma imagem {luz} com {len(caixas)} rosto(s)." if caixas else f"Vejo uma imagem {luz} e nenhum rosto.", "ok": True}
        if cmd == "consentir":
            p["rosto_consentido"] = True
            return {"reply": "Autorização registrada. Diga «cadastre meu rosto como <nome>» (de frente, só você na imagem). Guardo só um vetor numérico, nunca a foto, e «esqueça meu rosto» apaga tudo.", "ok": True}
        if cmd == "esquecer":
            k = self.rostos.esquecer()
            p["rosto_consentido"], p["dono"] = False, ""
            return {"reply": f"Apaguei {k} rosto(s) cadastrado(s) e revoguei a autorização.", "ok": True}
        if cmd in ("cadastrar", "quem") and not p["rosto_consentido"]:
            return {"reply": "Para reconhecer rostos eu preciso da sua autorização explícita. Se quiser, diga «autorizo reconhecer meu rosto».", "ok": False}
        if cmd == "cadastrar":
            nome = (arg or p.get("dono") or "").strip()
            if not nome:
                return {"reply": "Como devo te chamar? Diga «cadastre meu rosto como Felipe».", "ok": False}
            vs = []
            for _ in range(FRAMES_CADASTRO):
                img, err = self._quadro()
                if img is None:
                    return {"reply": err, "ok": False}
                cx = self.detector(img)
                if len(cx) != 1:
                    return {"reply": f"Preciso ver exatamente um rosto (vi {len(cx)}). Fique de frente para a câmera, sozinho na imagem.", "ok": False}
                vs.append(embedding(img, cx[0]))
            self.rostos.cadastrar(nome, vs)
            p["dono"] = nome
            return {"reply": f"Prontinho, {nome}: guardei seu rosto como um vetor ({len(vs)} amostras). Não guardei nenhuma foto. Teste com «quem sou eu?».", "ok": True}
        if cmd == "quem":
            if not self.rostos.dados:
                return {"reply": "Ainda não conheço nenhum rosto. Diga «cadastre meu rosto como <nome>».", "ok": False}
            img, err = self._quadro()
            if img is None:
                return {"reply": err, "ok": False}
            cx = self.detector(img)
            if not cx:
                return {"reply": "Não achei nenhum rosto na imagem.", "ok": False}
            res = []
            for b in cx[:3]:
                nome, sim = self.rostos.reconhecer(embedding(img, b))
                res.append(f"parece o(a) **{nome}** ({sim:.0%})" if nome else f"não reconheço ({sim:.0%} de semelhança com o mais parecido)")
            return {"reply": "Olhando: " + "; ".join(res) + ". (É um palpite, não uma prova.)", "ok": True}
        return {"reply": "Não entendi esse comando.", "ok": False}

    def falar_resposta(self, texto: str) -> None:
        """Se a voz está ligada, lê a resposta em voz alta em segundo plano (sem travar a conversa)."""
        if not self.p["voz"] or not self.voz.disponivel():
            return
        limpo = re.sub(r"[*_`#•⟨⟩]|🧠|✅|🖥️|🛑|🔒", "", texto)
        limpo = re.sub(r"\s+", " ", limpo).strip()[:300]
        threading.Thread(target=self.voz.falar, args=(limpo,), daemon=True).start()


def handle(n, raw: str) -> dict | None:
    cmd = parse(raw)
    if not cmd:
        return None
    s = getattr(n, "_sentidos", None)
    if s is None:
        s = n._sentidos = Sentidos(n)
    return s.executar(*cmd)
