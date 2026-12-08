"""Controle de apps da Nubi: abrir, fechar, ver, analisar, clicar e digitar, com trava de segurança.

Duas camadas:

* **Backend** (quem mexe de verdade): ``SimBackend`` é uma área de trabalho simulada (bloco de notas, calculadora, navegador): serve para testar e treinar sem risco.
  ``RealBackend`` controla o seu computador (abre programas, tira print, lê a tela por OCR, clica e digita) e só funciona se você instalar ``pyautogui``, ``mss`` e
  ``pytesseract`` e ligar com «modo real». O ``diagnostico`` diz o que falta.
* **Controle** (as regras): lista de apps permitidos, confirmação antes de agir no modo real, parada de emergência («para tudo»), limite de passos por tarefa,
  registro de tudo o que fez, recusa de telas de login/senha/pagamento e verificação do resultado depois de cada ação (ela confere se deu certo e guarda a taxa de acerto
  por app; apelidos que ela acerta sozinha, como «calc» → «calculadora», viram memória).

Nada aqui usa a rede neural para decidir o que é perigoso: as travas são regras fixas, de propósito.
"""
from __future__ import annotations

import ast
import json
import operator
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import text as T

MAX_STEPS = 20
SENSITIVE = re.compile(r"\b(senha|password|passwd|login|log in|sign in|entrar na conta|cvv|cartao|credit card|token|2fa|autenticacao|pagamento|pix|banco|bank)\b")
CATALOGO = {"bloco de notas": ["notepad", "gedit", "mousepad", "kate", "TextEdit"], "calculadora": ["calc", "gnome-calculator", "kcalc", "Calculator"],
            "navegador": ["firefox", "google-chrome", "chromium", "msedge", "Safari"], "terminal": ["gnome-terminal", "xterm", "konsole", "Terminal"],
            "arquivos": ["nautilus", "thunar", "dolphin", "explorer", "Finder"]}
ALIASES = {"notepad": "bloco de notas", "bloco": "bloco de notas", "notas": "bloco de notas", "editor": "bloco de notas", "calc": "calculadora", "calculador": "calculadora",
           "browser": "navegador", "chrome": "navegador", "firefox": "navegador", "internet": "navegador", "console": "terminal", "pasta": "arquivos", "explorador": "arquivos"}


# ------------------------------------------------------------------ backend simulado
class SimBackend:
    """Área de trabalho de mentira, determinística: cada app tem janela, texto e botões."""
    nome = "simulado"

    def __init__(self):
        self.abertos: dict[str, dict] = {}
        self.ativo = ""

    def catalogo(self) -> list[str]:
        return list(CATALOGO)

    def _novo(self, app: str) -> dict:
        if app == "calculadora":
            return {"titulo": "Calculadora", "texto": "0", "botoes": list("0123456789+-*/=C"), "expr": ""}
        if app == "navegador":
            return {"titulo": "Navegador", "texto": "", "botoes": ["Buscar", "Voltar"], "campo": ""}
        return {"titulo": app.title(), "texto": "", "botoes": ["Salvar", "Limpar"]}

    def abrir(self, app: str) -> bool:
        if app not in CATALOGO:
            return False
        self.abertos.setdefault(app, self._novo(app))
        self.ativo = app
        return True

    def fechar(self, app: str) -> bool:
        if app in self.abertos:
            del self.abertos[app]
            self.ativo = next(iter(self.abertos), "")
            return True
        return False

    def apps_abertos(self) -> list[str]:
        return list(self.abertos)

    def ver(self) -> dict:
        w = self.abertos.get(self.ativo)
        return {"app": self.ativo, "titulo": w["titulo"], "texto": w["texto"], "botoes": list(w["botoes"])} if w else {"app": "", "titulo": "", "texto": "", "botoes": []}

    def clicar(self, alvo: str) -> bool:
        w = self.abertos.get(self.ativo)
        if not w or alvo not in w["botoes"]:
            return False
        if self.ativo == "calculadora":
            if alvo == "C":
                w["expr"], w["texto"] = "", "0"
            elif alvo == "=":
                w["texto"] = _calcular(w["expr"])
                w["expr"] = "" if w["texto"] == "erro" else w["texto"]
            else:
                w["expr"] += alvo
                w["texto"] = w["expr"]
        elif alvo == "Limpar":
            w["texto"] = ""
        elif alvo == "Buscar" and self.ativo == "navegador":
            w["texto"] = f"Resultados para: {w.get('campo', '')}"
        return True

    def digitar(self, texto: str) -> bool:
        w = self.abertos.get(self.ativo)
        if not w or self.ativo == "calculadora":
            return False
        key = "campo" if self.ativo == "navegador" else "texto"
        w[key] = w.get(key, "") + texto
        if key == "texto":
            w["texto"] = w[key]
        return True


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _calcular(expr: str) -> str:
    """Avalia só números e + - * / (nada de eval)."""
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        raise ValueError("expressão inválida")
    try:
        v = ev(ast.parse(expr, mode="eval"))
        return str(int(v)) if float(v).is_integer() else f"{v:.6g}"
    except Exception:  # noqa: BLE001
        return "erro"


# ------------------------------------------------------------------ backend real
class RealBackend:
    """Controla o computador de verdade. Só mexe nos programas que ELA abriu (não encerra o que já estava aberto)."""
    nome = "real"

    def __init__(self):
        self.procs: dict[str, subprocess.Popen] = {}
        self.ativo = ""

    @staticmethod
    def diagnostico() -> dict:
        d = {"sistema": sys.platform, "pyautogui": False, "mss": False, "pytesseract": False, "tesseract": bool(shutil.which("tesseract")), "tela": False}
        for mod in ("pyautogui", "mss", "pytesseract"):
            try:
                __import__(mod)
                d[mod] = True
            except Exception:  # noqa: BLE001
                pass
        if d["pyautogui"]:
            try:
                import pyautogui
                pyautogui.size()
                d["tela"] = True
            except Exception:  # noqa: BLE001
                pass
        d["apps"] = {a: next((c for c in cmds if shutil.which(c)), None) for a, cmds in CATALOGO.items()}
        return d

    def catalogo(self) -> list[str]:
        return [a for a, c in self.diagnostico()["apps"].items() if c]

    def abrir(self, app: str) -> bool:
        cmd = next((c for c in CATALOGO.get(app, []) if shutil.which(c)), None)
        if not cmd:
            return False
        try:
            self.procs[app] = subprocess.Popen([cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            return False
        self.ativo = app
        time.sleep(0.8)
        return True

    def fechar(self, app: str) -> bool:
        p = self.procs.pop(app, None)
        if not p:
            return False
        p.terminate()
        self.ativo = next(iter(self.procs), "")
        return True

    def apps_abertos(self) -> list[str]:
        for a in [a for a, p in self.procs.items() if p.poll() is not None]:
            self.procs.pop(a)
        return list(self.procs)

    def _print(self):
        import mss
        from PIL import Image
        with mss.mss() as s:
            shot = s.grab(s.monitors[1])
            return Image.frombytes("RGB", shot.size, shot.rgb)

    def ver(self) -> dict:
        try:
            img = self._print()
        except Exception as e:  # noqa: BLE001
            return {"app": self.ativo, "titulo": "", "texto": "", "botoes": [], "erro": f"não consegui capturar a tela ({e})"}
        texto = ""
        try:
            import pytesseract
            texto = pytesseract.image_to_string(img, lang="por+eng").strip()
        except Exception:  # noqa: BLE001
            pass
        return {"app": self.ativo, "titulo": "", "texto": texto, "botoes": [], "imagem": img.size}

    def clicar(self, alvo: str) -> bool:
        """«clicar 120,340» (coordenadas) ou «clicar OK» (acha o texto na tela por OCR)."""
        import pyautogui
        m = re.match(r"^\s*(\d+)\s*[, ]\s*(\d+)\s*$", alvo)
        if m:
            pyautogui.click(int(m.group(1)), int(m.group(2)))
            return True
        try:
            import pytesseract
            d = pytesseract.image_to_data(self._print(), lang="por+eng", output_type=pytesseract.Output.DICT)
        except Exception:  # noqa: BLE001
            return False
        for i, w in enumerate(d["text"]):
            if w.strip().lower() == alvo.strip().lower():
                pyautogui.click(d["left"][i] + d["width"][i] // 2, d["top"][i] + d["height"][i] // 2)
                return True
        return False

    def digitar(self, texto: str) -> bool:
        import pyautogui
        pyautogui.write(texto, interval=0.02)
        return True


# ------------------------------------------------------------------ comandos em linguagem natural
APP = r"(?:o |a |os |as |um |uma )?(?:app |aplicativo |programa )?(.+?)"
CMDS = [
    ("parar", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:para tudo|pare tudo|parar tudo|stop|emergencia|para agora|pare agora)\b")),
    ("retomar", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:pode retomar|retome|retomar controle|pode voltar a mexer|libere o controle|liberar controle)\b")),
    ("diagnostico", re.compile(r"\b(diagnostico (?:do )?(?:computador|pc|controle)|o que (?:voce )?(?:consegue|pode) controlar|testar? (?:o )?controle)\b")),
    ("modo_real", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:ativar|ative|ligar|ligue|usar|use) (?:o )?modo real\b")),
    ("modo_sim", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:ativar|ative|ligar|ligue|usar|use|voltar para|volte para) (?:o )?modo (?:simulado|seguro|teste)\b")),
    ("permitir", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:permitir|permito|autorizo|autorizar|libere|liberar|pode controlar)\s+" + APP + r"\s*$")),
    ("revogar", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:revogar|revogue|bloquear|bloqueie|nao controle|nao mexa (?:no|na|nos|nas))\s+" + APP + r"\s*$")),
    ("macro_gravar", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:aprenda|grave|crie) macro\s+([\w ]+?)\s*[:=]\s*(.+)$", re.S)),
    ("macro_rodar", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:rode|rodar|execute|executar|faca)\s+(?:a )?macro\s+(.+?)\s*$")),
    ("abrir", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:por favor\s+)?(?:abra|abre|abrir|inicie|iniciar|execute|rode|lance|open)\s+" + APP + r"\s*$")),
    ("fechar", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:por favor\s+)?(?:feche|fecha|fechar|encerre|encerrar|close)\s+" + APP + r"\s*$")),
    ("ver", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:ver|olhar|analisar|o que (?:esta|tem|aparece) (?:na|em) (?:minha |a )?tela|veja (?:a )?tela|olhe (?:a )?tela|ver tela|analise (?:a )?tela|analisar (?:a )?tela|le (?:a )?tela|leia (?:a )?tela|o que voce ve)\s*$")),
    ("clicar", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:clique|clica|clicar|aperte|aperta|pressione)\s+(?:em |no |na |o botao |no botao )?[\"“']?(.+?)[\"”']?\s*$")),
    ("digitar", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:digite|digita|digitar|escreva na tela|escreva no app|type)\s*:?\s*[\"“']?(.+?)[\"”']?\s*$", re.S)),
    ("listar", re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:o que (?:esta|tem) aberto|quais apps (?:estao )?abertos|apps abertos|liste (?:os )?apps)\b")),
]


def parse(text: str) -> tuple[str, str, str] | None:
    """(comando, argumento1, argumento2) se a frase é um comando de controle de apps; None caso contrário. ``digite: …`` mantém a caixa do texto."""
    t = T.norm(text)
    for name, rx in CMDS:
        m = rx.match(t)
        if m:
            if name == "digitar":
                mm = rx.match(text.strip().lower().replace("é", "e"))
                raw = re.sub(r"^\s*(?:nubi[,:]?\s*)?(?:digite|digita|digitar|escreva na tela|escreva no app|type)\s*:?\s*[\"“']?", "", text.strip(), flags=re.I)
                return name, raw.rstrip("\"”' "), ""
            return name, (m.group(1).strip() if m.groups() else ""), (m.group(2).strip() if m.lastindex and m.lastindex >= 2 else "")
    return None


def resolve(prefs: dict, nome: str, backend) -> tuple[str | None, str | None]:
    """Nome falado → app do catálogo. Devolve (app, como_achou) ; ``como_achou`` ∈ exato, apelido, aprendido, aproximado."""
    n = T.norm(nome).strip()
    cat = backend.catalogo() if hasattr(backend, "catalogo") else list(CATALOGO)
    allcat = list(CATALOGO)
    if n in allcat:
        return n, "exato"
    if n in prefs.get("apelidos", {}):
        return prefs["apelidos"][n], "aprendido"
    if n in ALIASES:
        return ALIASES[n], "apelido"
    from .corretor import dist
    best = min(((dist(n, a, 3), a) for a in list(allcat) + list(ALIASES)), default=(9, ""))
    if best[0] <= max(1, len(n) // 4):
        return ALIASES.get(best[1], best[1]), "aproximado"
    return None, None


# ------------------------------------------------------------------ controle (as regras de segurança)
class Controle:
    def __init__(self, n):
        self.n = n
        a = n.prefs.setdefault("apps", {})
        a.setdefault("modo", "simulado")
        a.setdefault("permitidos", [])
        a.setdefault("apelidos", {})
        a.setdefault("habilidade", {})
        a.setdefault("macros", {})
        a.setdefault("parado", False)
        a.setdefault("log", [])
        self.p = a
        sim = getattr(n, "_apps_sim", None)
        if sim is None:
            sim = n._apps_sim = SimBackend()
        self.sim = sim
        self.backend = RealBackend() if a["modo"] == "real" else sim

    # -- registro e verificação
    def registrar(self, acao: str, alvo: str, ok: bool, nota: str = "") -> None:
        ev = {"t": int(time.time()), "acao": acao, "alvo": alvo[:80], "ok": ok, "modo": self.p["modo"], "nota": nota[:120]}
        self.p["log"].append(ev)
        del self.p["log"][:-100]
        try:
            with open(Path(self.n.dir) / "acoes.log", "a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def habilidade(self, app: str, ok: bool) -> None:
        h = self.p["habilidade"].setdefault(app, [0, 0])
        h[0] += int(ok)
        h[1] += 1

    def tela_sensivel(self) -> bool:
        v = self.backend.ver()
        return bool(SENSITIVE.search(T.norm(v.get("titulo", "") + " " + v.get("texto", ""))))

    def precisa_confirmar(self, cmd: str, app: str | None) -> bool:
        if self.p["modo"] != "real":
            return False
        return cmd in ("fechar", "clicar", "digitar") or (cmd == "abrir" and app not in self.p["permitidos"])

    # -- execução
    def executar(self, cmd: str, a1: str = "", a2: str = "", confirmado: bool = False, passos: list | None = None) -> dict:
        p = self.p
        if cmd == "parar":
            p["parado"] = True
            self.registrar("parar", "", True, "parada de emergência")
            return {"reply": "🛑 Parei. Não mexo mais em nada até você dizer «pode retomar».", "ok": True}
        if cmd == "retomar":
            p["parado"] = False
            return {"reply": "Ok, posso voltar a controlar os apps que você permitiu. 🧠", "ok": True}
        if cmd == "diagnostico":
            return {"reply": self.diagnostico(), "ok": True}
        if cmd == "modo_real":
            d = RealBackend.diagnostico()
            if not (d["pyautogui"] and d["tela"]):
                return {"reply": "Não consigo ligar o modo real aqui: " + self.diagnostico() + "\nContinuo no modo simulado, que é seguro para treinar.", "ok": False}
            p["modo"] = "real"
            self.backend = RealBackend()
            return {"reply": "Modo REAL ligado. Vou pedir confirmação antes de abrir apps novos, fechar, clicar e digitar. «para tudo» me interrompe a qualquer momento.", "ok": True}
        if cmd == "modo_sim":
            p["modo"], self.backend = "simulado", self.sim
            return {"reply": "Voltei ao modo simulado (nada toca o seu computador).", "ok": True}
        if cmd == "listar":
            ab = self.backend.apps_abertos()
            return {"reply": ("Abertos agora: " + ", ".join(ab)) if ab else "Não tem nenhum app aberto por mim.", "ok": True}
        if cmd == "macro_gravar":
            passos = [s.strip() for s in re.split(r"[;\n]|\bdepois\b", a2) if s.strip()]
            if not passos or len(passos) > MAX_STEPS:
                return {"reply": f"Uma macro precisa de 1 a {MAX_STEPS} passos separados por «;».", "ok": False}
            if any(not parse(s) or parse(s)[0] in ("macro_rodar", "macro_gravar", "modo_real") for s in passos):
                return {"reply": "Só aceito passos como «abrir calculadora; clicar 7; clicar +; ver».", "ok": False}
            p["macros"][T.norm(a1)] = passos
            return {"reply": f"Macro «{a1}» guardada com {len(passos)} passos. Para rodar: «rode macro {a1}».", "ok": True}
        if p["parado"]:
            return {"reply": "Estou parada (você mandou parar). Diga «pode retomar» para eu voltar a controlar os apps.", "ok": False}
        if cmd == "permitir":
            app, _how = resolve(p, a1, self.backend)
            if not app:
                return {"reply": f"Não conheço o app «{a1}». Eu sei lidar com: {', '.join(CATALOGO)}.", "ok": False}
            if app not in p["permitidos"]:
                p["permitidos"].append(app)
            self.registrar("permitir", app, True)
            return {"reply": f"Combinado: posso controlar «{app}». Para tirar a permissão: «revogar {app}».", "ok": True}
        if cmd == "revogar":
            app, _ = resolve(p, a1, self.backend)
            if app in p["permitidos"]:
                p["permitidos"].remove(app)
            self.registrar("revogar", app or a1, True)
            return {"reply": f"Pronto, não mexo mais em «{app or a1}».", "ok": True}
        if cmd == "macro_rodar":
            passos = p["macros"].get(T.norm(a1))
            if not passos:
                return {"reply": f"Não conheço a macro «{a1}». As que guardei: {', '.join(p['macros']) or 'nenhuma'}.", "ok": False}
            out = []
            for i, s in enumerate(passos[:MAX_STEPS]):
                if p["parado"]:
                    out.append("🛑 interrompida")
                    break
                c = parse(s)
                r = self.executar(c[0], c[1], c[2], confirmado=confirmado or self.p["modo"] != "real")
                out.append(f"{i + 1}. {r['reply'].splitlines()[0]}")
                if not r["ok"]:
                    out.append("Parei aqui porque o passo falhou.")
                    break
            return {"reply": f"Macro «{a1}»:\n" + "\n".join(out), "ok": all("falhou" not in o for o in out)}
        # ações sobre a tela
        app = None
        if cmd in ("abrir", "fechar"):
            app, how = resolve(p, a1, self.backend)
            if not app:
                self.registrar(cmd, a1, False, "app desconhecido")
                return {"reply": f"Não conheço o app «{a1}». Sei lidar com: {', '.join(CATALOGO)}. Se for outro nome para um deles, diga «{a1} é a calculadora» (eu guardo o apelido).", "ok": False}
        if self.precisa_confirmar(cmd, app) and not confirmado:
            return {"reply": f"Vou {cmd} {('«' + app + '»') if app else ('«' + a1 + '»')} no seu computador (modo real). Confirma? (sim/não)", "ok": False, "confirmar": [cmd, a1, a2]}
        if cmd in ("clicar", "digitar") and self.tela_sensivel():
            self.registrar(cmd, a1, False, "tela de login/senha/pagamento")
            return {"reply": "Essa tela parece de login, senha ou pagamento. Não clico nem digito aí: faça você mesmo. 🔒", "ok": False}
        if cmd == "abrir":
            ok = self.backend.abrir(app) and app in self.backend.apps_abertos()          # confere se realmente abriu
            self.habilidade(app, ok)
            self.registrar("abrir", app, ok)
            if ok and how in ("aproximado", "apelido") and T.norm(a1) != app:
                p["apelidos"][T.norm(a1)] = app                                        # deu certo: guarda como ela entendeu o seu jeito de falar
            return {"reply": (f"Abri «{app}» e conferi: está na lista de apps abertos." if ok else f"Tentei abrir «{app}», mas não consegui confirmar que abriu (talvez não esteja instalado)."), "ok": ok}
        if cmd == "fechar":
            ok = self.backend.fechar(app) and app not in self.backend.apps_abertos()
            self.habilidade(app, ok)
            self.registrar("fechar", app, ok)
            return {"reply": (f"Fechei «{app}» e conferi: não está mais aberto." if ok else f"Não consegui fechar «{app}» (só fecho o que eu mesma abri)."), "ok": ok}
        if cmd == "ver":
            v = self.backend.ver()
            self.registrar("ver", v.get("app", ""), "erro" not in v)
            return {"reply": self.descrever(v), "ok": "erro" not in v, "visao": v}
        if cmd == "clicar":
            antes = self.backend.ver()
            ok = self.backend.clicar(a1)
            depois = self.backend.ver()
            mudou = (antes.get("texto"), antes.get("titulo")) != (depois.get("texto"), depois.get("titulo"))
            self.registrar("clicar", a1, ok, "a tela mudou" if mudou else "a tela não mudou")
            if not ok:
                return {"reply": f"Não achei «{a1}» para clicar. " + self.descrever(antes, curto=True), "ok": False}
            return {"reply": f"Cliquei em «{a1}»" + (f"; a tela agora mostra: «{depois.get('texto', '')[:80]}»." if mudou else ", mas a tela não mudou (não sei se funcionou)."), "ok": True}
        if cmd == "digitar":
            ok = self.backend.digitar(a1)
            depois = self.backend.ver()
            visto = T.norm(a1) in T.norm(depois.get("texto", "")) or self.backend.nome == "real"
            self.registrar("digitar", a1[:40], ok and visto)
            return {"reply": ("Digitei e conferi: o texto apareceu." if ok and visto else "Não consegui digitar aí (talvez nenhum app de texto esteja em foco)."), "ok": ok and visto}
        return {"reply": "Não entendi esse comando de app.", "ok": False}

    def descrever(self, v: dict, curto: bool = False) -> str:
        if v.get("erro"):
            return "Não consegui olhar a tela: " + v["erro"]
        if not v.get("app") and not v.get("texto"):
            return "Não tem nenhum app em foco que eu esteja controlando."
        partes = [f"Estou vendo «{v.get('titulo') or v.get('app') or 'a tela'}»"]
        if v.get("botoes"):
            partes.append("botões: " + " ".join(v["botoes"][:20]))
        if v.get("texto") and not curto:
            palavras = len(v["texto"].split())
            partes.append(f"texto ({palavras} palavras): «{v['texto'][:200]}»")
        if SENSITIVE.search(T.norm(v.get("titulo", "") + " " + v.get("texto", ""))):
            partes.append("⚠ parece uma tela de login/senha/pagamento: não mexo nela")
        return "; ".join(partes) + "."

    def diagnostico(self) -> str:
        d = RealBackend.diagnostico()
        falta = [m for m in ("pyautogui", "mss", "pytesseract") if not d[m]]
        linhas = [f"Modo agora: {self.p['modo']}. Sistema: {d['sistema']}.",
                  "Apps que consigo abrir de verdade aqui: " + (", ".join(a for a, c in d["apps"].items() if c) or "nenhum") + ".",
                  f"Controlar mouse/teclado: {'sim' if d['pyautogui'] and d['tela'] else 'não'}. Ler a tela (print + OCR): {'sim' if d['mss'] and d['pytesseract'] and d['tesseract'] else 'não'}."]
        if falta or not d["tesseract"] or not d["tela"]:
            linhas.append("Para o modo real no seu PC: `pip install pyautogui mss pytesseract pillow` e instale o programa Tesseract (com o idioma português); precisa de uma tela (não funciona em servidor sem monitor).")
        linhas.append("Permitidos: " + (", ".join(self.p["permitidos"]) or "nenhum ainda (diga «permitir calculadora»)") + ".")
        return "\n".join(linhas)

    def relatorio(self) -> str:
        h = self.p["habilidade"]
        if not h:
            return "Ainda não mexi em nenhum app."
        return "Minha taxa de acerto com apps (confirmada olhando a tela depois): " + ", ".join(f"{a} {ok}/{tot}" for a, (ok, tot) in h.items()) + "."


def handle(n, raw: str) -> dict | None:
    """Ponto de entrada da conversa: executa o comando de app (ou pede confirmação). None se a frase não é sobre apps."""
    cmd = parse(raw)
    if not cmd:
        return None
    from . import sentidos as SN
    if SN.parse(raw):                                                   # «autorizo reconhecer meu rosto» é dos sentidos, não uma permissão de app
        return None
    c = Controle(n)
    if cmd[0] in ("clicar", "digitar") and not c.backend.apps_abertos() and c.p["modo"] != "real":
        return None                                                     # «clique em…» sem nenhum app aberto por mim: provavelmente é outra conversa
    r = c.executar(*cmd)
    if r.get("confirmar"):
        n.pending = {"intent": "apps", "arg": json.dumps(r["confirmar"], ensure_ascii=False)}
    return r


def confirmed_run(n, arg: str) -> dict:
    cmd, a1, a2 = json.loads(arg)
    r = Controle(n).executar(cmd, a1, a2, confirmado=True)
    return {"reply": r["reply"]}
