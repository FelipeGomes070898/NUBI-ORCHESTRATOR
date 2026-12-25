"""Conversa e ações da Nubi: intenções que ela reconhece (aprendidas pela rede), ensino em linguagem natural e execução de pedidos."""
from __future__ import annotations

import re
import time

import numpy as np

from . import implicito as IM
from . import provider as PV
from . import source as S
from . import text as T

# intenção -> (descrição, frases de partida). A rede começa com isto e continua aprendendo com você.
INTENTS = {
    "saudacao": ("Cumprimentar", ["oi", "olá nubi", "bom dia", "boa tarde", "boa noite", "e aí nubi", "hello nubi", "oi tudo bem"]),
    "quem_e": ("Dizer quem é e como funciona", ["quem é você", "o que é a nubi", "como você funciona", "quantos neurônios você tem", "você é uma rede neural", "how do you work",
                                                 "o que são neurônios de picos", "como você aprende"]),
    "ajuda": ("Dizer o que sabe fazer", ["o que você sabe fazer", "ajuda", "quais comandos", "o que posso pedir", "me ajude", "what can you do", "como te ensino"]),
    "status": ("Estado do sistema", ["como está o sistema", "o maestro está ligado", "status", "tem alguma produção rodando", "o sistema está funcionando", "estado do maestro",
                                      "está tudo bem com o sistema", "system status"]),
    "projetos": ("Listar projetos", ["liste meus projetos", "quais vídeos eu tenho", "últimos vídeos", "mostre meus projetos", "o que eu já produzi", "list my projects"]),
    "criar_video": ("Criar um vídeo", ["crie um vídeo sobre", "produza um vídeo sobre", "quero um vídeo sobre", "faça um vídeo de", "gere um vídeo sobre", "make a video about",
                                        "cria um vídeo curto sobre", "preciso de um vídeo sobre"]),
    "ideias_thumb": ("Ideias de miniatura", ["ideias de miniatura", "me dê ideias de thumb", "sugira uma thumbnail", "miniatura para o último vídeo", "ideias de capa para o vídeo",
                                              "thumbnail ideas"]),
    "descobrir": ("Pesquisar vídeos virais no YouTube", ["pesquise no youtube o que está viral", "procure o que está bombando no youtube", "ache algo que viralizou esta semana",
                                                           "quais conteúdos passaram de um milhão de visualizações", "busque tendências recentes do youtube", "find what went viral this week on youtube",
                                                           "search trending content with millions of views", "encontre o que explodiu em visualizações nas últimas semanas",
                                                           "mostre o que está em alta no youtube", "pesquise vídeos virais recentes", "descubra vídeos que viralizaram"]),
    "estudar": ("Estudar o código-fonte", ["estude o código", "aprenda o sistema", "atualize seu conhecimento", "estude o código-fonte do sistema", "reestude o sistema",
                                           "leia o código e aprenda", "study the source code"]),
    "forcar_aprendizado": ("Aprendizado forçado (treinar até acertar)", ["force o aprendizado", "treine até acertar", "aprendizado forçado", "treino forçado", "reforce o que você aprendeu",
                                                                         "repita o treino até acertar tudo", "force the learning", "train until you get it right"]),
    "treinar_linguagem": ("Treinar a linguagem neural", ["treine a linguagem", "estude a linguagem", "aprenda a falar", "treine sua fala", "treine o modelo de linguagem neural",
                                                        "train your language model"]),
    "falar": ("Escrever com a linguagem neural", ["fale sobre", "escreva sobre", "escreva um texto sobre", "diga algo sobre", "me explique falando sobre", "write something about"]),
}

# Mais frases de partida por intenção (jeitos diferentes de pedir a mesma coisa: informal, formal, pergunta, ordem).
# São o que mais ajuda a Nubi a entender frases que nunca viu: a rede só generaliza entre palavras que aparecem nos exemplos.
_MORE = {
    "saudacao": ["olá", "e aí", "fala nubi", "tudo bem com você", "como vai você", "hey nubi", "oi, bom dia", "olá, boa tarde", "boa noite nubi", "e ae", "hi nubi", "tudo joia"],
    "quem_e": ["quem é a nubi", "me conte sobre você", "o que você é", "você é uma ia", "como é feita a sua rede", "de que você é feita", "quantas sinapses você tem", "você pensa de verdade",
               "explique como você funciona por dentro", "o que é uma rede de picos", "qual é a sua arquitetura", "quem criou você"],
    "ajuda": ["o que você consegue fazer", "quais são os seus comandos", "lista de comandos", "como uso você", "me diga o que posso pedir", "preciso de ajuda com a nubi", "quais são as suas funções",
              "o que você faz", "me mostre as opções", "como eu começo"],
    "status": ["o sistema está online", "como está o maestro", "o maestro está funcionando", "tem produção em andamento", "algum vídeo está sendo gerado", "está tudo certo com o sistema",
               "qual o estado do sistema", "o servidor está de pé", "me diga o status", "como andam as produções"],
    "projetos": ["quais são os meus projetos", "lista de vídeos", "mostre os vídeos que fiz", "meus vídeos recentes", "me mostre o que já foi gerado", "quais projetos eu tenho", "ver meus projetos"],
    "criar_video": ["crie um vídeo", "faça um vídeo sobre", "quero gerar um vídeo sobre", "produza um vídeo curto sobre", "monte um vídeo de", "preciso de um vídeo de", "pode criar um vídeo sobre",
                    "gera um vídeo sobre", "novo vídeo sobre", "crie um filme sobre"],
    "ideias_thumb": ["ideias de capa", "me dê ideias de miniatura", "sugira miniaturas", "como fazer a thumb do vídeo", "thumbnail para o vídeo", "preciso de uma capa pro vídeo",
                     "sugestões de thumbnail", "ideias para a miniatura"],
    "descobrir": ["pesquise vídeos que estão em alta", "o que está viralizando no youtube", "ache vídeos virais", "procure tendências no youtube", "busque vídeos com muitas visualizações",
                  "vídeos virais da semana", "descubra o que está bombando", "pesquise no youtube vídeos de sucesso recente"],
    "estudar": ["estude o código-fonte", "leia o projeto e aprenda", "aprenda o código", "atualize seu conhecimento do sistema", "reestude o código", "estude o repositório", "releia o código",
                "estude a pasta do projeto"],
    "forcar_aprendizado": ["force o treino", "treine até acertar tudo", "faça o aprendizado forçado", "reforce o treino", "repita o treino até errar menos", "treino forçado agora", "force a aprendizagem",
                           "treine de novo até acertar"],
    "treinar_linguagem": ["treine a linguagem neural", "treine sua escrita", "aprenda a escrever", "estude a fala", "treine o seu modelo de linguagem", "melhore sua linguagem", "treine a sua fala"],
    "falar": ["fale sobre", "escreva algo sobre", "diga alguma coisa sobre", "escreva um parágrafo sobre", "me conte algo sobre", "redija sobre", "fale um pouco sobre", "escreva um texto curto sobre"],
}
for _k, _extra in _MORE.items():
    INTENTS[_k] = (INTENTS[_k][0], INTENTS[_k][1] + [x for x in _extra if x not in INTENTS[_k][1]])

SENSOR_PATTERNS = {                      # humor ideal para cada situação (o «ambiente» que dá a recompensa no aprendizado por reforço)
    "ALERTA": [{"ERROR": 1.0, "WORK": 0.3}, {"ERROR": 0.8}, {"ERROR": 1.0, "WEB": 1.0}],
    "COMEMORAR": [{"SUCCESS": 1.0, "SOCIAL": 0.3}, {"SUCCESS": 0.8, "WEB": 1.0}, {"SUCCESS": 1.0}],
    "OBSERVAR": [{"WORK": 1.0, "WEB": 0.4}, {"WORK": 0.7, "SOCIAL": 0.5, "TYPING": 0.5}, {"TYPING": 1.0, "SOCIAL": 1.0}, {"WORK": 1.0, "WEB": 1.0}],
    "DESCANSAR": [{"SILENCE": 1.0}, {"WEB": 1.0}, {"WEB": 1.0, "SILENCE": 0.7}, {"SILENCE": 0.7, "TYPING": 0.1}],
}


def bootstrap_brain(n) -> None:
    """Primeira vez: ensina as intenções básicas e treina o humor por REFORÇO (a rede tenta, recebe recompensa/punição e vai acertando)."""
    # os neurônios de sensor precisam de sinapses mais fortes para disparar a camada oculta com poucos sensores ativos
    net = n.net
    m = (net.kind == 0) & (net.pre >= net.n_in - n.n_sens)
    net.w[m] *= 4.0
    net.w0[m] = net.w[m]
    for name, (desc, phrases) in INTENTS.items():
        n.add_label(name, "intent", desc)
    for mood in ("ALERTA", "COMEMORAR", "OBSERVAR", "DESCANSAR"):
        n.add_label(mood, "mood", "Humor")
    warmup_mood(n, trials=600)                                       # primeiro o humor (reforço), depois as frases: um não atrapalha o outro
    for ep in range(3):
        for name, (_d, phrases) in INTENTS.items():
            for ph in phrases:
                n.teach(ph, name, kind="intent", passes=2 if ep == 0 else 1, add_vocab=(ep == 0))


def warmup_mood(n, trials: int = 600, seed: int = 11, neg: float = 1.0) -> float:
    """Aprendizado por reforço puro: a rede escolhe um humor para uma combinação de sensores e é recompensada (+1) ou punida (−1)."""
    rng = np.random.default_rng(seed)
    hits = []
    moods = list(SENSOR_PATTERNS)
    for t in range(trials):
        want = moods[int(rng.integers(len(moods)))]
        pats = SENSOR_PATTERNS[want]
        s = {k: 0.0 for k in T.SENSORS}
        for k, v in pats[int(rng.integers(len(pats)))].items():
            s[k] = v * float(rng.uniform(0.8, 1.0))
        eps = max(0.0, 0.5 * (1 - t / (0.6 * trials)))               # explora no começo e depois usa o que aprendeu
        d = n.act(("mood",), "", s, epsilon=eps, rng=rng)
        ok = d["label"] == want
        n.reward(+1.0 if ok else -neg)                       # punição mais suave que a recompensa: não apaga o que já deu certo em outros padrões
        hits.append(ok)
    return float(np.mean(hits[-40:]))


# ------------------------------------------------------------------ conversa
EXPLAIN = re.compile(r"^\s*(como (funciona|funcionam|faz|fazer|e feito|posso|faco|gero|gera|crio|cria|usar|uso)|o que (e|sao|faz)|explique|explica|por que|porque|onde (fica|esta|ficam)|para que|qual a diferenca)\b")
YES = re.compile(r"^(sim|s|pode|confirmo|confirma|confirmar|ok|claro|manda ver|vai|isso|yes|y)\b")
NO = re.compile(r"^(nao|n|cancela|cancelar|deixa|deixa pra la|esquece|no)\b")
GOOD = re.compile(r"\b(bom(?!\s+(?:dia|tarde|noite))|otimo|certo|correto|perfeito|acertou|era isso|isso mesmo|valeu|obrigad[oa]|show|legal|muito bem|boa nubi|good|great|thanks)\b|👍")
BAD = re.compile(r"\b(errado|errou|incorreto|ruim|nao era isso|nao foi isso|nao entendeu|wrong|bad)\b|👎")
TEACH_ARROW = re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:aprenda|aprende|ensino|lembre(?:-se)?|memorize|anote|learn)\s*(?:que|:)?\s*[\"“']?(.+?)[\"”']?\s*(?:=>|->|→)\s*[\"“']?(.+?)[\"”']?\s*$", re.I | re.S)
TEACH_WHEN = re.compile(r"^\s*(?:nubi[,:]?\s*)?quando eu (?:disser|falar|perguntar|pedir)\s*[:\"“']?\s*(.+?)[\"”']?\s*[,;]?\s*(?:então\s+)?(?:responda|diga|faça|faca|execute|fa[cç]a)\s*[:\"“']?\s*(.+?)[\"”']?\s*$", re.I | re.S)
FORCE = re.compile(r"\b(aprendizado forcado|treino forcado|treinamento forcado|forc[ae]r? (o |seu |todo o )?(aprendizado|treino|treinamento)|treine ate (acertar|aprender)|treina ate (acertar|aprender))\b")
TRAIN_LANG = re.compile(r"\b(trein\w+|estud\w+|aprend\w+) (a |sua |minha |o )?(linguagem|fala|falar|modelo de linguagem)")
SPEAK = re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:fale|fala|escreva|escreve|redija|diga|conte)\s+(?:algo |um texto |um par[aá]grafo |uma frase )?(?:sobre|de|do|da|dos|das)\s+(.+?)\s*[.!?]?\s*$", re.I)
CONTINUE = re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:continue|continua|complete|completa)\s*[:\-]\s*(.+)$", re.I | re.S)
EVAL = re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:se avalie|avalie-se|avalie(?: seu| o)? (?:aprendizado|treino|conhecimento)|avaliacao|boletim|quanto (?:voce )?acerta|como (?:esta|vai|anda) (?:o )?seu (?:aprendizado|treino))\b")
TEACH_FACT = re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:aprenda|lembre(?:-se)?|memorize|anote|saiba)\s+que\s+(.+)$", re.I | re.S)

INTENT_ALIASES = {"status": "status", "estado": "status", "projetos": "projetos", "criar video": "criar_video", "criar vídeo": "criar_video", "estudar": "estudar",
                  "ajuda": "ajuda", "saudacao": "saudacao", "ideias de miniatura": "ideias_thumb", "miniatura": "ideias_thumb"}


QUESTION = re.compile(r"^\s*(?:e\s+)?(como|qual|quais|quem|quando|quanto|quantos|quantas|onde|o que|por que|porque|para que|pra que|da para|vale a pena|existe|posso|devo)\b")
TAUGHT_MIN = 0.27          # semelhança mínima com uma pergunta ensinada para eu responder com ela (escolhida no conjunto de ajuste de benchmark_vendas.txt)
NEAR_MIN = 0.12            # entre este valor e TAUGHT_MIN não respondo: mostro as 3 perguntas mais parecidas
TAUGHT_SURE = 0.60         # acima disto a pergunta ensinada vale mais que o palpite da rede


def takes_taught(th: dict, low: bool, sim: float) -> bool:
    """A resposta ensinada ganha da rede? Se a rede tem certeza de uma intenção/resposta, só quando a pergunta é quase igual à ensinada."""
    sure = not low and th["kind"] in ("intent", "custom")
    return sim >= (TAUGHT_SURE if sure else TAUGHT_MIN)


def _taught_reply(n, raw: str, card: dict, sim: float, th: dict | None = None) -> dict:
    label = "topic:" + card["topic"]
    i = n.label_index(label)
    if th is not None and i is not None:
        n.last = dict(th, label=label, kind="topic", best=i)                # «certo»/«errado» depois disto vale para o assunto
    text = card["text"]
    if sim < 0.45:                                                          # não tenho certeza: digo qual pergunta entendi e mostro as vizinhas
        near = [c["title"] for _s, c in n._qidx.match(raw)[1:3]]
        text = f"Entendi como «{card['title']}»:\n{text}" + (f"\n\nSe não era isso, pergunte: {' · '.join('«' + x + '»' for x in near)}." if near else "")
    return _reply(n, text, label=label, kind="topic", confidence=round(sim, 3), cards=[card])


def min_confidence(kind: str) -> float:
    """Confiança mínima para a Nubi AGIR sobre o que entendeu (intenção exige mais: agir por palpite errado é pior que perguntar)."""
    return 0.35 if kind == "intent" else 0.25


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", T.norm(s)).strip("-")[:40] or "x"


def _reply(n, text, **kw) -> dict:
    d = {"reply": text, "label": "", "kind": "", "confidence": 0.0, "cards": [], "pending": n.pending and {k: v for k, v in n.pending.items() if k != "fn"},
         "learned": None, "t": time.time()}
    d.update(kw)
    return d


def _remember(n, user, out) -> None:
    n.history.append({"t": time.time(), "user": user, "nubi": out["reply"][:400], "label": out.get("label", "")})
    del n.history[:-300]


# ------------------------------------------------------------------ corretor de digitação (moderado)
CORR_OFF = re.compile(r"\b(para de me corrigir|pare de me corrigir|nao me corrij\w+|nao precisa me corrigir|sem correcao|nao corrija)\b")
CORR_ON = re.compile(r"\b(pode me corrigir|me corrij\w+ (?:se|quando)|volte a me corrigir|pode corrigir)\b")
NOTICE_EVERY = 5          # no máximo um aviso de correção a cada 5 mensagens: ajudar sem encher
NOTICE_MAX_WORDS = 1      # e só uma palavra por aviso


def _corr(n) -> dict:
    c = n.prefs.setdefault("corretor", {})
    c.setdefault("modo", "normal")            # normal: usa a correção e avisa de vez em quando · quieto: usa a correção e nunca avisa
    c.setdefault("grafias", {})               # erro → [palavra, vezes que deu certo]; com 2 acertos a Nubi passa a aceitar essa grafia sozinha
    c.setdefault("recusadas", [])             # palavras que você rejeitou: nunca mais mexo nelas
    c.setdefault("avisadas", {})              # palavra → quantas vezes avisei (não repito o mesmo aviso)
    c.setdefault("turno", 0)
    c.setdefault("ultimo_aviso", -99)
    c.setdefault("sem_entender", 0)
    return c


def _corrector_command(n, t: str) -> str | None:
    c = _corr(n)
    if CORR_OFF.search(t):
        c["modo"] = "quieto"
        return "Combinado: continuo entendendo seus erros de digitação, mas não aviso mais. Se mudar de ideia, diga «pode me corrigir». 🧠"
    if CORR_ON.search(t):
        c["modo"] = "normal"
        return "Certo! Vou te avisar só de vez em quando, sem encher. 🧠"
    return None


def _lexicon(n):
    from .corretor import Lexico
    key = (len(n.df), len(n.cards), len(n.examples), len(n.labels))
    if getattr(n, "_lex_key", None) != key:
        n._lex, n._lex_key = Lexico(n), key
    return n._lex


def _autocorrect(n, raw: str) -> tuple[str, list[dict]]:
    """Corrige erros de digitação ANTES de pensar. Não mexe em comandos de ensino, aspas, links, caminhos nem em respostas curtas (sim/não)."""
    if n.pending or "=>" in raw or "->" in raw or "→" in raw or re.search(r"[\"“”'`/\\@]|https?:|\w\.\w", raw) or TEACH_FACT.match(raw) or TEACH_ARROW.match(raw):
        return raw, []
    from .corretor import corrigir
    c = _corr(n)
    aceitas = {k: v[0] for k, v in c["grafias"].items() if v[1] >= 2}
    return corrigir(raw, _lexicon(n), aceitas=aceitas, recusadas=set(c["recusadas"]))


def _after_typo(n, raw: str, fixed: str, changes: list[dict], out: dict) -> dict:
    """Moderação: corrige em silêncio, avisa raramente, aprende com o seu silêncio ou com a sua recusa e, se não entendeu duas vezes seguidas, mostra opções."""
    c = _corr(n)
    c["turno"] += 1
    prev = c.get("ultima")                                           # a correção da mensagem anterior, para ler a sua reação
    c["ultima"] = None
    refused = re.match(r"^\s*(nao|n[aã]o era|eu quis dizer|quis dizer|errado)\b", T.norm(raw)) and prev
    if refused:
        for ch in prev:
            if ch["tipo"] == "ortografia":
                c["recusadas"] = (c["recusadas"] + [T.norm(ch["de"]).lower()])[-60:]
                c["grafias"].pop(T.norm(ch["de"]).lower(), None)
        n.reward(-0.3)
        n.stats["corretor_recusas"] = n.stats.get("corretor_recusas", 0) + 1
    elif prev and out.get("kind") not in ("unknown", ""):          # seguiu a conversa e deu certo: o palpite de grafia vale
        for ch in prev:
            if ch["tipo"] == "ortografia":
                g = c["grafias"].setdefault(T.norm(ch["de"]).lower(), [T.norm(ch["para"]).lower(), 0])
                g[1] += 1
    if changes:
        n.stats["corretor_correcoes"] = n.stats.get("corretor_correcoes", 0) + len(changes)
        c["ultima"] = changes
        if out.get("kind") == "unknown":
            c["ultima"] = None                                       # nada aprendido com uma correção que não levou a resposta nenhuma
        shown = [ch for ch in changes if ch["tipo"] in ("ortografia", "cola") and c["avisadas"].get(T.norm(ch["de"]).lower(), 0) < 1]
        if shown and c["modo"] == "normal" and c["turno"] - c["ultimo_aviso"] >= NOTICE_EVERY and out.get("kind") != "unknown":
            ch = shown[0]
            c["avisadas"][T.norm(ch["de"]).lower()] = c["avisadas"].get(T.norm(ch["de"]).lower(), 0) + 1
            c["ultimo_aviso"] = c["turno"]
            out["reply"] += f"\n\n_(só um toque: entendi «{ch['de']}» como «{ch['para']}»)_"
            out["corrected"] = changes
    if out.get("kind") == "unknown":
        c["sem_entender"] += 1
        if c["sem_entender"] >= 2:
            out["reply"] += "\n\nJá não entendi duas seguidas, desculpe. Quer ver o que sei fazer? Diga «ajuda». Ou me ensine: «aprenda: sua frase => resposta»."
            c["sem_entender"] = 0
    else:
        c["sem_entender"] = 0
    if len(c["avisadas"]) > 300:
        c["avisadas"] = dict(list(c["avisadas"].items())[-150:])
    return out


def converse(n, text: str, studio=None) -> dict:
    with n.lock:
        raw = (text or "").strip()
        if not raw:
            return _reply(n, "Pode falar: eu estou ouvindo. 🧠")
        n.stats["messages"] += 1
        n.sensors.update(TYPING=1.0, SOCIAL=1.0, SILENCE=0.0)
        n.sense(studio)
        t = T.norm(raw)
        mode_reply = _corrector_command(n, t)
        if mode_reply:
            out = _reply(n, mode_reply, label="corretor", kind="intent", confidence=1.0, learned="preferência de correção")
        else:
            from . import apps as _ap
            from . import sentidos as _sn
            from . import crescimento as _cr
            from . import vendas as _vd
            fixed, changes = (raw, []) if (_ap.parse(raw) or _sn.parse(raw) or _cr.parse(T.norm(raw)) or _vd.parse(raw)) else _autocorrect(n, raw)     # comandos de app já vêm certos: não mexe neles
            out = _converse(n, fixed, T.norm(fixed), studio)
            out = _after_typo(n, raw, fixed, changes, out)
            if IM.ASK.search(t):
                n._prev = None
                out = _reply(n, IM.report(n), label="aprendizado_implicito", kind="intent", confidence=1.0, learned="relatório")
            else:
                ev = IM.observe(n, fixed, out)
                if ev:
                    out["implicit"] = ev
                IM.remember(n, fixed, out)
                from . import crescimento as _cg
                _cg.depois_da_resposta(n, out)
        out["mood"] = n.mood(studio)["mood"]
        if getattr(n, "_sentidos", None) is not None:
            n._sentidos.falar_resposta(out["reply"])
        _remember(n, raw, out)
        n._autosave()
        return out


def _converse(n, raw: str, t: str, studio) -> dict:
    # 1) confirmação de uma ação pendente (sim/não) — vira recompensa ou punição
    if n.pending:
        if YES.match(t):
            p, n.pending = n.pending, None
            n.reward(+1.0)
            res = run_action(n, p["intent"], p["arg"], studio, confirmed=True)
            return _reply(n, "✅ " + res["reply"], label=p["intent"], kind="intent", learned="reforço positivo: confirmou a ação")
        if NO.match(t):
            n.pending = None
            n.reward(-1.0)
            return _reply(n, "Tudo bem, cancelei. Aprendi que não era isso que você queria agora. 🧠", learned="reforço negativo: cancelou a ação")
        n.pending = None                                              # falou de outra coisa: a pendência cai
    # 1a) controle de apps: comandos fixos e com trava de segurança (não passam pela rede: ação no computador não pode depender de palpite)
    from . import apps as AP
    r = AP.handle(n, raw)
    if r is not None:
        return _reply(n, ("🖥️ " if r["ok"] else "") + r["reply"], label="apps", kind="intent", confidence=1.0, learned=None)
    # 1a') sentidos (voz, audição, visão): comandos fixos; microfone e câmera só quando você pede
    from . import sentidos as SN
    rs = SN.handle(n, raw)
    if rs is not None:
        if rs.get("ouvido"):                                                # «me ouça»: o que ela ouviu vira a sua mensagem
            heard = rs["ouvido"]
            inner = _converse(n, heard, T.norm(heard), studio)
            return _reply(n, rs["reply"] + "\n\n" + inner["reply"], label=inner.get("label", ""), kind=inner.get("kind", ""), confidence=inner.get("confidence", 0.0))
        return _reply(n, rs["reply"], label="sentidos", kind="intent", confidence=1.0)
    # 1a'') crescimento de conexões (contar, limite, crescer agora, automático)
    from . import crescimento as CR
    rg = CR.handle(n, raw, studio)
    if rg is not None:
        return _reply(n, rg["reply"], label="crescimento", kind="intent", confidence=1.0)
    # 1a''') vendas: rascunho de anúncio, resultado (reforço do gatilho), placar e conta de lucro
    from . import vendas as VD
    rv = VD.handle(n, raw)
    if rv is not None:
        return _reply(n, rv["reply"], label="vendas", kind="intent", confidence=1.0)
    # 1b) avaliação de um resultado da última pesquisa de vídeos: «gostei do 2» / «não gostei do 3» (a Nubi aprende o seu gosto)
    mfb = re.search(r"\b(nao gostei|nao curti|descarte|ruim|odiei|gostei|curti|quero|use|usa|bom)\b\D{0,18}?(\d{1,2})\b", t)
    if mfb and studio is not None and _has_results(n) and len(T.tokens(raw, keep_stop=True)) <= 8:
        return _rate_result(n, int(mfb.group(2)), mfb.group(1) in ("gostei", "curti", "quero", "use", "usa", "bom"), studio)
    # 2) ensino em linguagem natural
    m = TEACH_ARROW.match(raw) or TEACH_WHEN.match(raw)
    if m:
        return _teach_pair(n, m.group(1).strip(), m.group(2).strip())
    m = TEACH_FACT.match(raw)
    if m:
        fact = m.group(1).strip()
        n.cards.append({"id": f"fato{len(n.cards)}{int(time.time())}", "topic": "memoria", "kind": "fato", "title": fact[:60], "text": fact, "ref": "ensinado por você"})
        n._learn_vocab(fact)
        if n.has_room("topic:memoria"):
            n.teach(fact, "topic:memoria", kind="topic", desc="O que você me ensinou", passes=3)
        return _reply(n, f"Anotei e aprendi: «{fact}». Pode me perguntar sobre isso depois.", learned="fato novo", label="topic:memoria", kind="topic")
    # 2b) aprendizado forçado e linguagem neural (comandos)
    asks = EXPLAIN.match(t) is not None                                   # «como funciona o aprendizado forçado?» é pergunta, não comando
    if FORCE.search(t) and not asks:
        return run_action(n, "forcar_aprendizado", "", studio) | {"label": "forcar_aprendizado", "kind": "intent", "confidence": 1.0, "cards": [], "pending": None, "learned": "aprendizado forçado", "t": time.time()}
    if EVAL.match(t):
        from .evaluate import evaluate, format_eval
        return _reply(n, format_eval(evaluate(n)), label="avaliar", kind="intent", confidence=1.0, learned="avaliação")
    if TRAIN_LANG.search(t) and not asks:
        return run_action(n, "treinar_linguagem", "", studio) | {"label": "treinar_linguagem", "kind": "intent", "confidence": 1.0, "cards": [], "pending": None, "learned": "linguagem neural", "t": time.time()}
    m = CONTINUE.match(raw)
    if m:
        return _reply(n, _speak_reply(n, m.group(1).strip(), keep_prompt=True), label="falar", kind="intent", confidence=1.0)
    m = SPEAK.match(raw)
    if m:
        ca, sim = S.match_question(n, m.group(1))                          # «fale sobre prova social»: se me ensinaram isso, respondo o que aprendi em vez de improvisar
        if ca is not None and sim >= 0.6:
            return _taught_reply(n, m.group(1), ca, sim)
    if m and (re.match(r"^\s*(?:nubi[,:]?\s*)?(escreva|escreve|redija|diga|conte)\b", t) or n.lm is not None):
        return _reply(n, _speak_reply(n, m.group(1).strip()), label="falar", kind="intent", confidence=1.0)
    # 3) avaliação do que a Nubi acabou de fazer (reforço)
    short = len(T.tokens(raw, keep_stop=True)) <= 8 and not QUESTION.match(t)     # «qual um bom preço?» é pergunta, não elogio
    if n.last and short and BAD.search(t if "👎" not in raw else raw + t):
        n.feedback(False)
        return _reply(n, "Entendi, errei. A rede enfraqueceu esse caminho. Se quiser, me ensine o certo: «aprenda: sua frase => resposta».", learned="reforço negativo")
    if n.last and short and GOOD.search(t if "👍" not in raw else raw + t):
        res = n.feedback(True)
        if res.get("learned"):
            return _reply(n, "Aprendi essa resposta: da próxima vez eu respondo sozinha, sem consultar o provedor. 🧠✨", learned="resposta do provedor aprendida")
        return _reply(n, "Boa! Reforcei esse caminho na rede. 🧠✨", learned="reforço positivo")
    # 4) pensar: a SNN decide o que você quer
    th = n.think(raw, kinds=("intent", "topic", "custom"))
    low = th["confidence"] < min_confidence(th["kind"]) or th["best"] < 0     # agir por palpite errado é pior que perguntar: ação exige mais confiança
    if re.search(r"^\s*(crie|cria|criar|produza|produzir|gere|gerar|fa[cç]a|fazer|monte|montar|quero|preciso|make|create|generate|produce)\b.*\b(v[ií]deos?|clipes?|video)\b", raw, re.I) \
            and not re.search(r"viral|virais|bombando|em alta|trending", raw, re.I) and n.label_index("criar_video") is not None:
        th = dict(th, label="criar_video", kind="intent", best=n.label_index("criar_video"), confidence=1.0)
        n.last = th
        low = False
    if re.search(r"(pesquis|procur|ach[ae]|busc|encontr|find|search|mostre|quais).*(v[ií]deos?|video).*(viral|virais|virou|viraliz|bombando|em alta|trending|milh)|(viral|virais|bombando).*(v[ií]deo|video)", raw, re.I):
        th = dict(th, label="descobrir", kind="intent", best=n.label_index("descobrir") or th["best"], confidence=1.0)
        n.last = th
        low = False
    if re.search(r"\best[uú]d\w*\b.*\b(c[oó]digo|fonte|sistema)\b|\b(aprenda|aprender)\b.*\bsistema\b", raw, re.I):
        th = dict(th, label="estudar", kind="intent", best=n.label_index("estudar") or th["best"], confidence=1.0)
        n.last = th
        low = False
    if not low and th["kind"] == "intent" and th["label"] in ("ideias_thumb", "projetos", "criar_video", "estudar", "forcar_aprendizado", "treinar_linguagem", "falar") and EXPLAIN.match(t):
        low = True                                                      # «como funciona…?» é pergunta sobre o assunto, não um pedido de execução
        th = dict(th, kind="topic")
    ca, sim = S.match_question(n, raw, [th["label"][6:]] if not low and th["label"].startswith("topic:") else None)      # pergunta parecida com uma que me ensinaram
    if ca is not None and takes_taught(th, low, sim):
        return _taught_reply(n, raw, ca, sim, th)
    if not low and th["kind"] == "intent":
        arg = _arg_of(th["label"], raw)
        arg = re.sub(r"^(o|a|os|as|um|uma)\s+", "", arg, flags=re.I).strip()
        if th["label"] == "criar_video" and len(arg) >= 3:
            if len(arg) < 12:
                arg = f"Um vídeo curto e envolvente sobre {arg}"
            n.pending = {"intent": "criar_video", "arg": arg}
            return _reply(n, f"Vou criar um vídeo (modo rápido, ~60 s) sobre: «{arg}». Posso começar? (sim/não)", label="criar_video", kind="intent",
                          confidence=th["confidence"], scores=th["scores"])
        res = run_action(n, th["label"], arg, studio)
        return _reply(n, res["reply"], label=th["label"], kind="intent", confidence=th["confidence"], scores=th["scores"], cards=res.get("cards", []))
    if not low and th["kind"] == "custom":
        return _reply(n, n.labels[th["best"]].get("response") or "…", label=th["label"], kind="custom", confidence=th["confidence"], scores=th["scores"])
    # assunto (ou incerto): responde com trechos reais do código/README que combinam com a pergunta
    topics = [l[len("topic:"):] for l, sc in th["ranking"] if l.startswith("topic:") and sc > 0][:2] if not low or th["ranking"] else []
    cards = S.search(n, raw, topics, k=3)
    if _provider_mode(n, studio) == "sempre":
        via = _via_provider(n, raw, th, cards, studio)
        if via:
            return via
    if cards and (cards[0]["score"] >= 2.0 or not low):
        taught = n.prefs.get("assuntos", {})
        names = ", ".join(S.TOPICS[x][0] if x in S.TOPICS else taught[x] for x in topics if x in S.TOPICS or x in taught)
        head = (f"Isto é sobre **{names}**. " if names and not low else "Encontrei isto que parece responder: ")
        body = "\n".join(f"• **{c['title']}** — {c['text']}  ⟨{c['ref']}⟩" for c in cards)
        return _reply(n, head + "\n" + body, label=th["label"], kind="topic", confidence=th["confidence"], scores=th["scores"], cards=cards)
    via = _via_provider(n, raw, th, cards, studio)                  # a rede não sabe: consulta o provedor (se você configurou e autorizou)
    if via:
        return via
    if ca is not None and sim >= NEAR_MIN:                          # parece com algo que me ensinaram, mas não o bastante para responder: ofereço as perguntas vizinhas
        near = [c["title"] for _s, c in n._qidx.match(raw)[:3]]
        return _reply(n, "Não tenho certeza do que você quis perguntar. Seria uma destas?\n" + "\n".join(f"• «{x}»" for x in near) + "\nSe não for, me ensine: «aprenda: sua pergunta => a resposta».",
                      label=th["label"], kind="unknown", confidence=th["confidence"], scores=th["scores"], learned=f"palavras novas: {th['new_words']}")
    guess = th["label"].replace("topic:", "") if th["label"] else ""
    return _reply(n, "Ainda não sei responder isso com segurança" + (f" (meu melhor palpite é «{guess}»)" if guess else "") +
                  ". Me ensine: «aprenda: sua pergunta => a resposta» — ou peça para eu estudar o código (“estude o código”).",
                  label=th["label"], kind="unknown", confidence=th["confidence"], scores=th["scores"], learned=f"palavras novas: {th['new_words']}")


def _settings(n, studio):
    if studio is not None:
        return studio.settings
    try:
        from ._compat import load_settings
        return load_settings()
    except Exception:  # noqa: BLE001
        return None


def _provider_mode(n, studio) -> str:
    s = _settings(n, studio)
    return getattr(s, "nubi_provider_mode", "off") if s and getattr(s, "nubi_provider_url", "") else "off"


def _via_provider(n, raw: str, th: dict, cards: list[dict], studio) -> dict | None:
    if _provider_mode(n, studio) not in ("auto", "sempre"):
        return None
    prov = PV.from_settings(_settings(n, studio))
    if prov is None:
        return None
    try:
        ans = PV.ask(prov, raw, cards, n.history)
    except PV.ProviderError as e:
        return _reply(n, f"Não consegui consultar o provedor: {e}", label=th.get("label", ""), kind="unknown", confidence=th.get("confidence", 0.0))
    n.last = dict(th, provider={"q": raw, "a": ans, "model": prov.model})
    n.stats["provider_calls"] = n.stats.get("provider_calls", 0) + 1
    return _reply(n, ans + f"\n\n_(resposta do provedor «{prov.model}»; diga «certo» e eu aprendo para responder sozinha da próxima vez)_", label=th.get("label", ""),
                  kind="provider", confidence=th.get("confidence", 0.0), cards=cards[:3])


def _teach_pair(n, phrase: str, response: str) -> dict:
    key = T.norm(response).strip(" .!")
    intent = INTENT_ALIASES.get(key)
    if intent:
        n.teach(phrase, intent, kind="intent", passes=3)
        return _reply(n, f"Aprendi: quando você disser «{phrase}», eu faço «{intent}». 🧠", learned=f"{phrase} → {intent}", label=intent, kind="intent")
    name = "custom:" + _slug(phrase)
    if not n.has_room(name):                                            # os rótulos da rede acabaram: guarda como cartão (a busca acha), sem treinar a rede
        n.store_pair(phrase, response)
        return _reply(n, f"Anotei «{phrase}» → «{response[:120]}», mas os {n.capacity} rótulos da minha rede já estão em uso: guardei na memória de textos "
                         "(eu acho por palavras parecidas, sem treinar os neurônios). Para ter respostas exatas, use mais neurônios (--neurons, até 1000) ou crie um cérebro novo.",
                      learned="par guardado como cartão", label="topic:memoria", kind="topic")
    n.teach(phrase, name, kind="custom", desc=phrase[:60], response=response, passes=3)
    n._learn_vocab(phrase)
    return _reply(n, f"Aprendi: quando você disser «{phrase}», eu respondo «{response[:120]}». Pode testar!", learned=f"{phrase} → resposta", label=name, kind="custom")


def _speak_reply(n, prompt: str, keep_prompt: bool = False) -> str:
    """Resposta da linguagem neural; se ela ainda não aprendeu a falar, treina agora (rápido)."""
    if n.lm is None:
        r = n.train_language(epochs=25, time_budget=25.0)
        if not r.get("ok"):
            return "Ainda não tenho texto para treinar minha linguagem. Peça «estude o código» ou me ensine com «aprenda que …»."
    txt = n.speak(prompt, sentences=2)
    if not txt:
        return "Não consegui escrever sobre isso agora."
    if keep_prompt:
        txt = prompt.rstrip(" .") + " " + txt[:1].lower() + txt[1:]
    return f"🗣️ {txt}\n\n_(texto gerado pela minha linguagem neural; é uma rede pequena treinada no que estudei — pode errar. Diga «errado» ou «certo» para eu aprender.)_"


def _arg_of(intent: str, raw: str) -> str:
    if intent == "descobrir":
        return raw
    if intent == "falar":
        m = re.search(r"(?:sobre|de|do|da|about)\s+(.+)$", raw, re.I | re.S)
        return (m.group(1) if m else "").strip(" .?!")
    if intent != "criar_video":
        return ""
    m = re.search(r"(?:sobre|de|do|da|about|:)\s+(.+)$", raw, re.I | re.S)
    return (m.group(1) if m else "").strip(" .?!")


def run_action(n, intent: str, arg: str, studio, confirmed: bool = False) -> dict:
    if intent == "apps":                                              # ação de controle de app que estava esperando o seu «sim»
        from .apps import confirmed_run
        return confirmed_run(n, arg)
    rows = []
    try:
        rows = studio.list_projects() if studio else []
    except Exception:  # noqa: BLE001
        rows = []
    s = n.summary()
    if intent == "saudacao":
        syn = f"{s['synapses']:,}".replace(",", ".")
        return {"reply": f"Oi! Eu sou a Nubi 🧠, a IA do seu sistema ({s['neurons']} neurônios de picos, {syn} sinapses). Posso responder sobre o sistema, criar vídeos, "
                         "listar projetos e aprender o que você me ensinar. Diga «ajuda» para ver o que faço."}
    if intent == "quem_e":
        return {"reply": f"Sou a Nubi: uma rede neural de picos (SNN) com {s['neurons']} neurônios (entrada {s['input']}, ocultos {s['hidden']}, saída {s['output']}; "
                         f"{s['inhibitory']} inibitórios) e {s['synapses']} sinapses. Cada neurônio acumula carga elétrica e dispara ao atingir o limiar. Aprendo por STDP, por ensino "
                         f"(você mostra o certo) e por reforço (você elogia/corrige ou confirma ações). Já conheço {s['cards']} trechos do código e do README e {s['labels']} rótulos. "
                         "Tenho também uma linguagem neural pequena (treinada no que estudei) que escreve frases; não substituo um LLM."}
    if intent == "ajuda":
        return {"reply": "Posso: • explicar o sistema (pergunte «como funciona a miniatura?») • dizer o estado («status») • listar projetos • criar vídeo («crie um vídeo sobre …», eu peço confirmação) • pesquisar vídeos virais no YouTube («ache um vídeo viral recente com mais de 1 milhão de views»; diga «gostei do 2» para eu aprender o seu gosto) "
                         "• dar ideias de miniatura • estudar o código-fonte («estude o código») • treinar até acertar («force o aprendizado») • medir o que aprendi («avalie-se») • escrever com minha linguagem neural («treine a linguagem», «fale sobre …», «continue: …»). • ajudar a vender («crie um anúncio de …», «calcule o lucro: custo 20, preço 60», «como vender na internet») Para me ensinar: «aprenda: frase => resposta» ou «aprenda que …». "
                         "Para me corrigir: diga «errado» ou «certo» logo depois de uma resposta."}
    if intent == "status":
        run = [r for r in rows if r.get("running")]
        mstate = studio.maestro_state() if studio else "desconhecido"
        return {"reply": f"Maestro: **{mstate}**. Produções rodando: {len(run)}" + (" (" + ", ".join(r.get("title", r["id"]) for r in run[:3]) + ")" if run else "") +
                         f". Projetos no total: {len(rows)}. Meu humor agora: {n.mood(studio)['mood']}."}
    if intent == "projetos":
        if not rows:
            return {"reply": "Você ainda não tem projetos. Peça: «crie um vídeo sobre …»."}
        lines = [f"• {r.get('title', r['id'])} — {r.get('status', '?')}" for r in rows[:6]]
        return {"reply": "Seus últimos projetos:\n" + "\n".join(lines)}
    if intent == "ideias_thumb":
        try:
            done = next((r for r in rows if r.get("status") in ("done", "completed")), None)
            if not done:
                return {"reply": "Preciso de um vídeo concluído para sugerir miniaturas."}
            p = studio.load_project(done["id"])
            ideas = studio.thumb_ideas_for(p)[:5]
            return {"reply": f"Ideias de miniatura para «{done.get('title', '')}»:\n" + "\n".join(f"• {i['nome']}: «{i['texto']}» ({i['layout']})" for i in ideas) +
                             "\nGere a que gostar no projeto (cartão Ideias de miniatura)."}
        except Exception as e:  # noqa: BLE001
            return {"reply": f"Não consegui montar as ideias agora: {e}"}
    if intent == "descobrir":
        return _discover_action(n, arg, studio)
    if intent == "forcar_aprendizado":
        from .force import force_learn, format_report
        return {"reply": format_report(force_learn(n, time_budget=60.0))}
    if intent == "treinar_linguagem":
        r = n.train_language()
        if not r.get("ok"):
            return {"reply": r["msg"]}
        ppl = f" Perplexidade de validação: {r['val_ppl']}." if r.get("val_ppl") else ""
        return {"reply": f"🗣️ Treinei minha linguagem neural: {r['tokens']} palavras lidas, vocabulário de {r['vocab']}, {r['epochs']} épocas, perda {r['loss']} "
                         f"(perplexidade de treino {r['train_ppl']}).{ppl} Peça: «fale sobre …» ou «continue: …»."}
    if intent == "falar":
        return {"reply": _speak_reply(n, arg or "o sistema")}
    if intent == "estudar":
        r = S.study_source(n, background=True)
        return {"reply": f"Começando a estudar o código-fonte e o README ({r.get('stage', '')}). Acompanhe o progresso na tela da Nubi; leva cerca de um minuto."}
    if intent == "criar_video":
        if not confirmed:
            return {"reply": "Diga o tema: «crie um vídeo sobre …»."}
        fn = getattr(studio, "quick_video", None) if studio else None
        if not fn:
            return {"reply": "Sem o painel não consigo iniciar a produção (abra o painel e peça de novo)."}
        try:
            r = fn(arg)
            return {"reply": f"Produção iniciada: «{r['title']}» (modo rápido). Acompanhe em Projetos."}
        except Exception as e:  # noqa: BLE001
            return {"reply": f"Não consegui iniciar: {e}"}
    return {"reply": "Ainda não sei fazer isso."}


# ------------------------------------------------------------------ pesquisar vídeos virais
def _has_results(n) -> bool:
    cid = n.prefs.get("search_channel", "")
    return bool((n.prefs.get("search_ch", {}).get(cid, {}) if cid else n.prefs.get("search", {})).get("last"))


def _fmt_views(v: int) -> str:
    return f"{v / 1e6:.1f} mi" if v >= 1e6 else f"{v / 1e3:.0f} mil"


def _discover_action(n, raw: str, studio) -> dict:
    from .search import SearchSkill, parse_request
    from ._compat import YouTubeError
    if studio is None or not hasattr(studio, "discover_videos"):
        return {"reply": "Para pesquisar no YouTube eu preciso do painel (conta Google conectada ou chave de API). Abra o painel e peça de novo."}
    found, topic = parse_request(raw)
    cid = _pick_channel(n, raw, studio)
    try:
        out = studio.discover_videos(topic, found, channel_id=cid)
    except (YouTubeError, ValueError) as e:
        return {"reply": f"Não consegui pesquisar: {e}"}
    c = out["criteria"]
    ch = out.get("channel")
    head = ((f"Para o canal «{ch['name']}» ({', '.join(ch['topics'][:2]) or 'seu nicho'}). ") if ch else "(Sem canal escolhido: cadastre o seu canal em Canais para eu buscar só o que ele precisa.) ") + (f"Pesquisei {', '.join('«' + q['query'] + '»' for q in out['queries'])} no YouTube: últimos {c['days']} dias, mais de {_fmt_views(c['min_views'])} de visualizações"
            + (f", idioma {c['language']}" if c.get("language") else "") + ".")
    if not out["results"]:
        return {"reply": head + " Nada passou nesses critérios. Quer afrouxar (ex.: «500 mil views», «4 semanas») ou mudar o tema?"}
    lines = [f"{i}. **{r['title']}** — {r['channel']} • {_fmt_views(r['views'])} views • {r['age_days']:.0f} dias • {r['per_hour']:,} views/h".replace(",", ".")
             + (f" • {r['outlier']}× o tamanho do canal" if r.get("outlier") else "") + f" • nota {r['score']}"
             + (f" • encaixe {int(r['fit'] * 100)}% ({', '.join(r.get('fit_words', [])[:3])})" if ch and r.get("fit") else "") + (" • ⚠ parecido com um vídeo seu" if r.get("similar_to_yours") else "")
             + f"\n   {r['url']}  _(busca: {r['strategy']})_" for i, r in enumerate(out["results"][:5], 1)]
    skill = SearchSkill(n.prefs)
    return {"reply": head + "\n" + "\n".join(lines) + "\n\nDiga «gostei do 2» ou «não gostei do 3» para eu aprender o que você procura. A nota é uma heurística (velocidade, tamanho do canal e curtidas), não uma medida oficial de viral.",
            "cards": []}


def _pick_channel(n, raw: str, studio) -> str:
    """Canal da pesquisa: o que você citou («para o canal X»), senão o último usado, senão o único cadastrado."""
    try:
        chs = studio.channels.list()
    except Exception:  # noqa: BLE001
        return ""
    t = T.norm(raw)
    for c in chs:
        if c.name and T.norm(c.name) in t:
            return c.id
    last = n.prefs.get("search_channel", "")
    if last and any(c.id == last for c in chs):
        return last
    return chs[0].id if len(chs) == 1 else ""


def _rate_result(n, idx: int, good: bool, studio) -> dict:
    cid = n.prefs.get("search_channel", "")
    last = (n.prefs.get("search_ch", {}).get(cid, {}) if cid else n.prefs.get("search", {})).get("last", [])
    if not 1 <= idx <= len(last):
        return _reply(n, f"Não tenho o resultado {idx}: a última pesquisa teve {len(last)}.")
    v = last[idx - 1]
    try:
        out = studio.discover_feedback(v["id"], good, cid)
    except KeyError:
        return _reply(n, "Esse resultado já não está na minha lista; pesquise de novo.")
    ints = ", ".join(out["interesses"][:5]) or "ainda nada"
    msg = (f"Anotei: {'gostou' if good else 'não gostou'} de «{v['title'][:70]}». " + ("Vou buscar mais assim. " if good else "Vou evitar esse tipo. ") +
           f"Estratégia «{out['strategy']}» agora vale {out['q']}. O que mais procuro por você: {ints}.")
    if good:
        msg += f"\nPara remodelar: {v['url']} (use «Remodelar em lote» e confirme que tem direito de transformar o conteúdo)."
    return _reply(n, msg, learned="gosto de pesquisa" + (" +" if good else " −"), label="descobrir", kind="intent")
