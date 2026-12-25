"""A Nubi aprende o sistema NA FONTE: lê o código (módulos, funções, rotas da API), o README e as legendas da interface, transforma tudo em
cartões de conhecimento e treina a rede de picos para reconhecer de que ASSUNTO cada pergunta trata. Reestudar é incremental e barato."""
from __future__ import annotations

import ast
import hashlib
import math
import re
import threading
import time
from pathlib import Path

from . import text as T

# assunto -> (rótulo legível, palavras-chave, pastas/arquivos)
TOPICS = {
    "producao": ("Produção de vídeo (pipeline)", "producao pipeline etapa roteiro narracao planejamento tomada montagem validacao projeto runner", ("pipeline/",)),
    "maestro": ("Maestro (motor de geração)", "maestro gpu modelo wangp instalar iniciar reiniciar queda memoria", ("maestro/",)),
    "audio": ("Áudio, vozes e mixagem", "audio voz vozes locutor narracao musica trilha efeito sonoro mixagem volume", ("audio/", "voices.py")),
    "edicao": ("Edição, efeitos e cenas animadas", "edicao efeito mapa grafico hud cena animada navio camera legenda transicao", ("fx/", "edit/")),
    "youtube": ("Publicação no YouTube", "youtube publicar agendar oauth conta google canal upload cota", ("youtube/",)),
    "crescimento": ("Crescimento, títulos e miniaturas", "crescimento titulo descricao tag hashtag miniatura thumb gancho retencao algoritmo", ("growth/",)),
    "transcricao": ("Transcrição e links", "transcrever transcricao whisper link download legenda yt-dlp inbox", ("transcribe/", "inbox.py")),
    "personagens": ("Personagens, elenco e retratos", "personagem elenco caricatura retrato rosto mascote", ("characters.py", "cast.py", "portraits.py")),
    "canais": ("Canais", "canal canais padrao nicho publico estilo", ("channels.py",)),
    "painel": ("Painel web e API", "painel interface aba tela botao api rota servidor", ("server/",)),
    "colab": ("Colab, notebook e reconexão", "colab notebook drive reconectar sessao tunel cloudflare retomar", ("notebooks/",)),
    "llm": ("Modelo de linguagem (roteiros)", "llm modelo linguagem qwen roteiro prompt json", ("llm/",)),
    "nubi": ("Nubi (esta IA)", "nubi rede neural picos snn neuronio sinapse reforco aprender", ("nubi/",)),
    "testes": ("Testes e garantias", "teste garantia pytest verificar", ("tests/",)),
    "sistema": ("Sistema, configuração e CLI", "sistema configuracao cli engine banco dados ambiente", ("engine.py", "config.py", "db.py", "cli.py", "__init__.py", "__main__.py")),
    "memoria": ("O que você me ensinou", "memoria fato ensinado lembrar", ()),
}


def topic_of_path(rel: str) -> str:
    for tid, (_n, _k, paths) in TOPICS.items():
        if any(rel.startswith(p) or rel == p for p in paths):
            return tid
    return "sistema"


def topic_of_text(text: str) -> str:
    tk = set(T.tokens(text))
    best, score = "sistema", 0
    for tid, (_n, kw, _p) in TOPICS.items():
        sc = len(tk & set(T.tokens(kw)))
        if sc > score:
            best, score = tid, sc
    return best


def _first(s: str, n: int = 330) -> str:
    s = " ".join((s or "").split())
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + "…"


def _py_cards(path: Path, rel: str) -> list[dict]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeDecodeError, OSError):
        return []
    topic = topic_of_path(rel)
    cards = []
    mod = ast.get_docstring(tree)
    if mod:
        cards.append({"topic": topic, "kind": "módulo", "title": rel, "text": _first(mod), "ref": f"{rel}:1"})
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            doc = ast.get_docstring(node)
            route = None
            for d in getattr(node, "decorator_list", []):
                if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr in ("get", "post", "put", "delete", "patch") and d.args \
                        and isinstance(d.args[0], ast.Constant) and isinstance(d.args[0].value, str):
                    route = (d.func.attr.upper(), d.args[0].value)
            if route:
                path_words = " ".join(route[1].replace("/", " ").replace("{", " ").replace("}", " ").split())
                t = topic_of_text(path_words + " " + (doc or "") + " " + node.name)
                t = t if t not in ("sistema", "painel") else ("painel" if "api" in route[1] else t)
                cards.append({"topic": t, "kind": "rota", "title": f"{route[0]} {route[1]}", "text": _first(doc or f"Rota da API ({node.name}).") + f" [{node.name}]",
                              "ref": f"{rel}:{node.lineno}"})
            elif doc and (not node.name.startswith("_") or node.name.startswith("step_")):
                cards.append({"topic": topic, "kind": "classe" if isinstance(node, ast.ClassDef) else "função", "title": f"{rel.rsplit('/', 1)[-1]}::{node.name}",
                              "text": _first(doc), "ref": f"{rel}:{node.lineno}"})
    return cards


def _readme_cards(path: Path) -> list[dict]:
    if not path.exists():
        return []
    txt = path.read_text(encoding="utf-8", errors="replace")
    cards, head, buf = [], "Visão geral", []
    for line in txt.splitlines() + ["## fim"]:
        if line.startswith("## "):
            body = " ".join(" ".join(buf).split())
            if body:
                for k in range(0, min(len(body), 1500), 450):
                    cards.append({"topic": topic_of_text(head + " " + body), "kind": "README", "title": head, "text": _first(body[k:k + 450], 450), "ref": "README.md"})
            head, buf = line[3:].strip(), []
        else:
            buf.append(line)
    return cards


def _ui_cards(root: Path) -> list[dict]:
    cards = []
    st = root / "archive_studio" / "server" / "static"
    idx = st / "index.html"
    if idx.exists():
        for m in re.finditer(r'<a href="#/(\w+)"[^>]*>([^<]+)</a>', idx.read_text(encoding="utf-8")):
            cards.append({"topic": "painel", "kind": "aba", "title": f"Aba {m.group(2).strip()}", "text": f"A aba «{m.group(2).strip()}» do painel (endereço #/{m.group(1)}).", "ref": "static/index.html"})
    for js in st.glob("*.js"):
        seen = set()
        for m in re.finditer(r"h\('h[123]', \{[^}]*\}, '([^']{12,90})'", js.read_text(encoding="utf-8", errors="replace")):
            t = m.group(1)
            if t not in seen:
                seen.add(t)
                cards.append({"topic": topic_of_text(t), "kind": "tela", "title": t, "text": f"Seção «{t}» da interface ({js.name}).", "ref": f"static/{js.name}"})
    return cards


SKIP_DIRS = {"__pycache__", "node_modules", "venv", "build", "dist", "site-packages"}


def _skip(rel: str) -> bool:
    """Pastas que não são código do projeto (ambientes virtuais, caches, pastas ocultas)."""
    return any(p in SKIP_DIRS or p.startswith(".") for p in rel.split("/")[:-1])


def source_files(root: Path) -> tuple[Path, list[Path]]:
    """(pacote, módulos .py que a Nubi estuda) de uma pasta: ``archive_studio/`` se existir, senão a pasta toda."""
    root = Path(root)
    pkg = root / "archive_studio" if (root / "archive_studio").is_dir() else root
    files = [f for f in sorted(pkg.rglob("*.py")) if not _skip(str(f.relative_to(pkg)).replace("\\", "/"))]
    return pkg, files


def gather(root: Path) -> list[dict]:
    root = Path(root)
    pkg, files = source_files(root)
    cards = _readme_cards(root / "README.md")
    for f in files:
        rel = str(f.relative_to(pkg)).replace("\\", "/")
        cards += _py_cards(f, rel)
    tests = root / "tests"
    if tests.is_dir():
        for f in sorted(tests.glob("test_*.py")):
            for c in _py_cards(f, "tests/" + f.name):
                if c["kind"] == "função" and "::test_" in c["title"]:
                    c["kind"] = "garantia"
                    c["topic"] = topic_of_text(c["title"] + " " + c["text"]) if topic_of_text(c["title"] + " " + c["text"]) != "sistema" else "testes"
                cards.append(c)
    nb = root / "notebooks" / "make_notebook.py"
    if nb.exists():
        cards.append({"topic": "colab", "kind": "módulo", "title": "notebooks/make_notebook.py", "text": "Gera o notebook do Colab (células de instalação, painel, reconexão e diagnóstico do Maestro).", "ref": "notebooks/make_notebook.py"})
    cards += _ui_cards(root)
    for i, c in enumerate(cards):
        c["id"] = hashlib.sha1((c["title"] + c["ref"] + c["text"]).encode()).hexdigest()[:10]
    return cards


def source_hash(root: Path) -> str:
    h = hashlib.sha1()
    root = Path(root)
    _pkg, files = source_files(root)
    for f in files + [root / "README.md"]:
        if f.exists():
            st = f.stat()
            h.update(f"{f.name}{st.st_size}{int(st.st_mtime)}".encode())
    return h.hexdigest()[:12]


def default_root() -> Path:
    """Pasta do projeto que a Nubi estuda por padrão: a raiz deste repositório (dentro do Archive Studio, a raiz dele)."""
    here = Path(__file__).resolve().parents[1]
    return here.parent if here.name == "archive_studio" else here


def _study(nubi, root: Path, max_per_topic: int, epochs: int) -> dict:
    ss = nubi.study_state
    t0 = time.time()
    try:
        ss.update(status="running", stage="Lendo o código-fonte e o README", done=0, total=0, log=[])
        cards = gather(root)
        for tid, (name, _k, _p) in TOPICS.items():
            nubi.add_label("topic:" + tid, "topic", name)
        with nubi.lock:
            old = {c["id"] for c in nubi.cards}
            fresh = [c for c in cards if c["id"] not in old]
            nubi.cards = [c for c in nubi.cards if c["topic"] == "memoria" or c["kind"] == "fato"] + cards                     # fatos ensinados ficam; o resto vem da fonte atual
        # conjunto de treino: poucos cartões por assunto (rápido), priorizando os mais informativos; só os novos se já estudou antes
        pool = fresh if old and len(fresh) < len(cards) else cards
        by: dict[str, list] = {}
        kind_w = {"README": 0, "módulo": 1, "rota": 2, "aba": 2, "tela": 3, "classe": 3, "função": 4, "garantia": 5}
        for c in sorted(pool, key=lambda c: (kind_w.get(c["kind"], 6), c["title"])):
            by.setdefault(c["topic"], []).append(c)
        train = [c for t, lst in by.items() for c in lst[:max_per_topic]]
        ss.update(total=len(train) * epochs, stage="Treinando a rede de picos com o que leu")
        with nubi.lock:
            for c in cards:
                nubi._learn_vocab(c["title"] + " " + c["text"])
            for tid, (tname, kw, _p) in TOPICS.items():                   # cada assunto também aprende o próprio nome e suas palavras-chave
                if tid != "memoria":
                    for variant in (tname, kw, tname + " " + kw):
                        nubi.teach(variant, "topic:" + tid, kind="topic", passes=2)
        done = 0
        rng_order = sorted(train, key=lambda c: c["id"])
        for ep in range(epochs):
            for c in rng_order:
                nubi.teach(c["title"] + " " + c["text"], "topic:" + c["topic"], kind="topic", passes=2 if ep == 0 else 1, add_vocab=False)
                done += 1
                if done % 25 == 0:
                    ss["done"] = done
        ss.update(status="done", done=done, stage="Pronto", cards=len(cards), at=time.time(), seconds=round(time.time() - t0, 1), trained=len(train),
                  source_hash=source_hash(root))
        nubi.stats["studied"] += 1
        nubi.save()
    except Exception as e:  # noqa: BLE001
        ss.update(status="failed", stage=f"Falhou: {e}")
    return dict(ss)


def needs_restudy(nubi, root=None) -> bool:
    """A Nubi já estudou o sistema antes, mas o código/README mudou desde então (ela ficou desatualizada)?"""
    st = nubi.study_state
    if st.get("status") in ("running",) or not st.get("at") or not st.get("source_hash"):
        return False                        # nunca estudou (o primeiro estudo é pedido pelo usuário) ou já está estudando
    try:
        return source_hash(Path(root) if root else default_root()) != st["source_hash"]
    except Exception:  # noqa: BLE001
        return False


def study_source(nubi, root=None, background: bool = False, max_cards_per_topic: int = 40, epochs: int = 2) -> dict:
    root = Path(root) if root else default_root()
    if nubi.study_state.get("status") == "running":
        return dict(nubi.study_state)
    if background:
        nubi.study_state.update(status="running", stage="Começando…", done=0, total=1)
        threading.Thread(target=_study, args=(nubi, root, max_cards_per_topic, epochs), daemon=True).start()
        return dict(nubi.study_state)
    return _study(nubi, root, max_cards_per_topic, epochs)


# ------------------------------------------------------------------ recuperação
ANDAIME = set(T.tokens("como qual quais quem quando quanto quantos quanta onde porque por que fazer faz faço fazendo posso pode poder devo deve "
           "quero queria preciso tenho tem ter sei saber saiba dá dar jeito vale pena é são foi estou está meu minha seu sua uma um me ajuda fala explica explique diga "
           "coisa alguma algum você vou vai isso esse essa boa bom bem melhor tudo nada muito muita oi mais não disse falou falar fico fica conta sobre", keep_stop=True))      # palavras que só montam a pergunta: quase não dizem o assunto


class QuestionIndex:
    """Índice das perguntas ensinadas (cartões com ``perguntas``): palavras com peso pela raridade, radicais e os sinônimos que você ensinou."""

    def __init__(self, nubi):
        self.syn = {}
        for group in nubi.prefs.get("sinonimos", []):
            toks = [t[0] for t in (T.tokens(w, keep_stop=True) for w in group) if t]
            for t in toks:
                self.syn[t] = toks[0]
        self.cards = [c for c in nubi.cards if c.get("perguntas")]
        self.q = [[self.feats(p) for p in c["perguntas"]] for c in self.cards]
        self.doc = [set().union(*qs, self.feats(c["text"])) for c, qs in zip(self.cards, self.q)]
        df: dict[str, int] = {}
        for d in self.doc:
            for f in d:
                df[f] = df.get(f, 0) + 1
        n = max(1, len(self.doc))
        self.idf = {f: math.log((1 + n) / (0.5 + c)) for f, c in df.items()}
        self.unk = math.log((1 + n) / 0.5)

    def feats(self, text: str) -> set[str]:
        toks = [self.syn.get(t, t) for t in T.tokens(text, keep_stop=True) if t not in T.STOP or t == "sem"]      # «sem estoque» e «sem pagar» mudam tudo
        big = [t for t in toks if t not in ANDAIME]
        return set(toks) | {a + "_" + b for a, b in zip(big, big[1:])} | {"p:" + t[:T.STEM] for t in toks if len(t) > T.STEM and t not in ANDAIME}

    def w(self, f: str) -> float:
        return self.idf.get(f, self.unk) * (0.15 if f in ANDAIME else 0.5 if f.startswith("p:") or "_" in f else 1.0)

    def match(self, query: str, topics: list[str] | None = None) -> list[tuple[float, dict]]:
        q = self.feats(query)
        nq = sum(self.w(f) ** 2 for f in q) ** 0.5
        tot = sum(self.w(f) for f in q)
        out = []
        for c, qs, d in zip(self.cards, self.q, self.doc):
            if not tot or not q & d:
                continue
            cos = max(sum(self.w(f) ** 2 for f in q & p) / (nq * (sum(self.w(f) ** 2 for f in p) ** 0.5) or 1.0) for p in qs)
            cover = sum(self.w(f) for f in q & d) / tot                      # quanto da sua pergunta aparece no texto (perguntas + resposta)
            out.append(((0.65 * cos + 0.35 * cover) * (1.1 if topics and c["topic"] in topics else 1.0), c))
        return sorted(out, key=lambda t: -t[0])


def match_question(nubi, query: str, topics: list[str] | None = None) -> tuple[dict | None, float]:
    """Cartão ensinado cuja pergunta mais se parece com a sua. Devolve (cartão, semelhança de 0 a 1)."""
    key = (len(nubi.cards), nubi.cards[-1]["id"] if nubi.cards else "", len(nubi.prefs.get("sinonimos", [])))
    if getattr(nubi, "_qidx_key", None) != key:
        nubi._qidx, nubi._qidx_key = QuestionIndex(nubi), key
    r = nubi._qidx.match(query, topics)
    return (r[0][1], min(1.0, r[0][0])) if r else (None, 0.0)


def search(nubi, query: str, topics: list[str] | None = None, k: int = 3) -> list[dict]:
    """Cartões mais próximos da pergunta (TF-IDF), com bônus para os assuntos que a rede indicou."""
    q = T.features(query)
    if not q:
        return []
    idf = nubi._idf()
    out = []
    for c in nubi.cards:
        ct = T.features(c["title"] + " " + c["text"])
        common = set(q) & set(ct)
        if not common:
            continue
        sc = sum(idf.get(f, 1.0) * (1.5 if "_" in f else 1.0) for f in common)
        sc /= (len(ct) ** 0.3)
        tt = set(T.tokens(c["title"]))
        sc += 0.8 * sum(idf.get(f, 1.0) for f in set(q) & tt)
        if topics and c["topic"] in topics:
            sc *= 1.4
        sc *= {"README": 1.3, "módulo": 1.2, "rota": 1.1, "garantia": 0.8, "tela": 0.6, "aba": 0.6, "fato": 1.6}.get(c["kind"], 1.0)      # texto explicativo vale mais que rótulo de tela
        out.append((sc, c))
    out.sort(key=lambda t: -t[0])
    return [dict(c, score=round(s, 2)) for s, c in out[:k]]
