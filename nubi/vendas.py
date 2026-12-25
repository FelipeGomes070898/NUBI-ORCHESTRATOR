"""A Nubi vendedora: escreve rascunhos de anúncio e aprende POR REFORÇO qual gatilho funciona melhor, com os resultados que você conta.

* «crie um anúncio de caneca térmica por R$ 60 para quem trabalha fora, mantém o café quente por 6 horas» → rascunho com um gatilho.
* «teve 200 visitas e 4 vendas» (ou «vendeu» / «não vendeu») → o gatilho usado ganha ou perde valor (amostragem de Thompson: ela explora no começo
  e passa a repetir o que vende).
* «qual gatilho vende mais?» → o placar, avisando quando ainda há poucos dados.
* «calcule o lucro: custo 20, preço 60, taxa 15%, frete 5, anúncio 8» → lucro por venda, margem e quanto dá para gastar em anúncio.

Regra fixa: ela nunca inventa depoimento, estoque, prazo ou resultado. O que só você sabe sai entre [colchetes] para completar com a verdade.
O texto vem de modelos prontos (a linguagem neural dela é pequena demais para escrever anúncio); o que ela aprende é QUAL modelo usar.
"""
from __future__ import annotations

import re
import time

import numpy as np

from . import text as T

# gatilho → (nome, abertura, reforço). {p} produto, {pub} público, {b} benefício
GATILHOS = {
    "problema": ("problema → solução", "{Pub}, cansou de [o problema que {p} resolve]?", "Com {p} você {b}."),
    "beneficio": ("benefício direto", "{B}: é isso que {p} faz por você.", "Pensado para {pub}."),
    "curiosidade": ("curiosidade", "Você sabia que [um fato verdadeiro e curioso sobre o problema]?", "Foi por isso que escolhemos {p}: você {b}."),
    "garantia": ("garantia / risco zero", "Teste {p} sem medo: você tem 7 dias depois de receber para desistir.", "Se não for para você, devolvo o dinheiro. Se for, você {b}."),
    "perda": ("aversão à perda", "Quanto [tempo ou dinheiro] {pub} perde todo mês sem resolver [o problema]?", "Com {p} você {b}."),
    "prova": ("prova social", "«[depoimento verdadeiro de um cliente, com autorização]»", "Quem já usa {p} conta: agora você também {b}."),
}
SOLTO = {"problema": "Conheça {p}: {b}.", "curiosidade": "Foi por isso que escolhemos {p}: {b}.", "garantia": "Se não for para você, devolvo o dinheiro. {B}.",
         "perda": "Conheça {p}: {b}.", "prova": "Conheça {p}: {b}."}
PRIOR = (1.0, 49.0)        # antes de qualquer dado ela supõe ~2 % de conversão em todos os gatilhos
VISITAS_SIMPLES = 100      # «vendeu»/«não vendeu» sem números vale como 100 visitas com 2 ou 0 vendas
MIN_VISITAS = 300          # abaixo disso o placar é só palpite

_N = r"(\d[\d.]*(?:,\d+)?|\d+)"
AD = re.compile(r"^\s*(?:nubi[,:]?\s*)?(?:por favor\s+)?(?:me\s+)?(?:crie|cria|criar|fa[cç]a|fa[zç]|monte|escreva|escreve|gere|quero)\s+(?:um |outro |mais um |uma )?(?:an[uú]ncio|texto de venda|copy|legenda de venda)"
                r"(?:\s+(?:de|do|da|dos|das|para vender|sobre|pra vender)\s+(.+?))?\s*[.!]?\s*$", re.I | re.S)
RES = re.compile(rf"\b{_N}\s*(?:visitas|visita|cliques|clique|pessoas viram|acessos)\b.*?\b{_N}\s*(?:vendas|venda|compras|compra|pedidos|pedido)\b|\b(?:nenhuma venda|sem vendas?)\b")
VISITAS = re.compile(rf"\b{_N}\s*(?:visitas|visita|cliques|clique|acessos)\b")
SOLD = re.compile(r"^\s*(?:o anuncio\s+)?(?:vendeu(?: bem| muito)?|vendi(?: tudo)?|deu venda)\s*[!.]*\s*$")
UNSOLD = re.compile(r"^\s*(?:o anuncio\s+)?(?:nao vendeu(?: nada)?|nao vendi(?: nada)?|ninguem comprou)\s*[!.]*\s*$")
BOARD = re.compile(r"\b(?:qual|quais) (?:gatilhos?|anuncios?) (?:que )?(?:vend\w+|funcion\w+) mais\b|\bplacar (?:dos gatilhos|de vendas)\b|\bqual gatilho (?:esta )?(?:vendendo|funcionando) (?:mais|melhor)\b")
PROFIT = re.compile(r"\bcalcul\w+\b.*\b(?:lucro|margem)\b|\bquanto (?:eu )?lucro\b.*\d")


def _num(s: str) -> float:
    """«1.200,50» → 1200.5; «19.90» → 19.9 (ponto seguido de 3 algarismos é milhar)."""
    s = s.strip(".")
    s = s.replace(".", "").replace(",", ".") if "," in s or re.fullmatch(r"\d{1,3}(\.\d{3})+", s) else s
    return float(s)


def _brl(v: float) -> str:
    return ("-" if v < 0 else "") + "R$ " + f"{abs(v):,.2f}".replace(",", "§").replace(".", ",").replace("§", ".")


def estado(n) -> dict:
    v = n.prefs.setdefault("vendas", {})
    v.setdefault("placar", {})                     # gatilho → [visitas, vendas]
    v.setdefault("ultimo", None)                   # {"gatilho", "arg"} do último anúncio, à espera do resultado
    return v


def escolher(n, rng: np.random.Generator, evitar: str = "") -> str:
    """Amostragem de Thompson: sorteia uma conversão plausível para cada gatilho, conforme os resultados, e usa a maior."""
    placar = estado(n)["placar"]
    best, top = "", -1.0
    for g in GATILHOS:
        if g == evitar:
            continue
        vis, ven = placar.get(g, (0, 0))
        s = rng.beta(PRIOR[0] + ven, PRIOR[1] + max(0.0, vis - ven))
        if s > top:
            best, top = g, s
    return best


def ler_pedido(arg: str) -> dict:
    """Separa produto, preço, público e benefício de um pedido escrito à vontade."""
    d = {"produto": "", "preco": "", "publico": "", "beneficio": ""}
    s = " ".join(arg.split())
    m = re.search(rf"(?:,?\s*(?:por|a|custa|preço|preco)\s*)?R\$\s*{_N}|,?\s*\bpor\s+{_N}(?:\s*reais)?|\b{_N}\s*reais", s, re.I)
    if m:
        d["preco"] = _brl(_num(next(g for g in m.groups() if g)))
        s = (s[:m.start()] + s[m.end():]).strip()
    m = re.search(r"(?:,|\bque\b|\bporque\b|:)\s*(.+)$", s)
    if m:
        d["beneficio"], s = re.sub(r"^(?:que|porque|ele|ela)\s+", "", m.group(1).strip(" ,.")), s[:m.start()].strip(" ,")
    m = re.search(r"\b(?:para|pra)\s+(.+)$", s)
    if m:
        d["publico"], s = m.group(1).strip(" ,."), s[:m.start()].strip(" ,")
    d["produto"] = re.sub(r"^(?:um|uma|o|a|os|as|meu|minha|meus|minhas)\s+", "", s, flags=re.I).strip(" ,.")
    return d


def anuncio(n, arg: str, rng: np.random.Generator | None = None) -> str:
    v = estado(n)
    ult = v.get("ultimo") or {}
    d = ler_pedido(arg or ult.get("arg", ""))
    if not d["produto"]:
        return "Anúncio de quê? Exemplo: «crie um anúncio de caneca térmica por R$ 60 para quem trabalha fora, mantém o café quente por horas»."
    g = escolher(n, rng or np.random.default_rng(), evitar=ult.get("gatilho", "") if not arg else "")
    nome, abre, reforca = GATILHOS[g]
    b = d["beneficio"] or "[o que muda na vida da pessoa]"
    pub = d["publico"] or "[quem você quer atender]"
    f = {"p": d["produto"], "pub": pub, "b": b, "B": b[:1].upper() + b[1:], "Pub": pub[:1].upper() + pub[1:]}
    if d["beneficio"]:                                                   # o benefício vem escrito à sua maneira («mantém o café quente»): entra solto, sem concordância errada
        reforca = SOLTO.get(g, reforca)
    linhas = [abre.format(**f), reforca.format(**f), f"{d['preco'] or '[preço total]'} · [prazo de entrega] · [formas de pagamento]", "👉 Me chama com a palavra «quero» que eu te mando o link."]
    v["ultimo"] = {"gatilho": g, "arg": arg or ult.get("arg", ""), "t": int(time.time())}
    corpo = "\n".join(linhas)
    falta = "\n\nComplete os [colchetes] só com informação verdadeira." if "[" in corpo else ""
    return (f"Rascunho com o gatilho **{nome}**:\n\n{corpo}{falta}\n\nDepois me conte o resultado («teve 200 visitas e 4 vendas», «vendeu» ou «não vendeu») e eu aprendo o que funciona. "
            "Quer outro gatilho? Diga «crie outro anúncio».")


def resultado(n, visitas: float, vendas: float) -> str:
    v = estado(n)
    ult = v.get("ultimo")
    if not ult:
        return "De qual anúncio? Primeiro peça «crie um anúncio de …»: assim eu sei qual gatilho avaliar."
    if vendas > visitas or visitas <= 0:
        return "Esses números não fecham: preciso de mais visitas do que vendas. Diga, por exemplo, «teve 200 visitas e 4 vendas»."
    p = v["placar"].setdefault(ult["gatilho"], [0, 0])
    p[0] += int(visitas)
    p[1] += int(vendas)
    nome = GATILHOS[ult["gatilho"]][0]
    return f"Aprendi: **{nome}** está com {p[1]} venda(s) em {p[0]} visitas ({100 * p[1] / p[0]:.1f} %). ".replace(".", ",", 1) + "Isso já muda a chance de eu escolher esse gatilho da próxima vez."


def placar(n) -> str:
    p = estado(n)["placar"]
    if not p:
        return "Ainda não tenho resultados seus. Peça «crie um anúncio de …», use e me conte quantas visitas e vendas teve."
    ordem = sorted(p.items(), key=lambda kv: -(kv[1][1] + PRIOR[0]) / (kv[1][0] + sum(PRIOR)))
    linhas = [f"• {GATILHOS[g][0]}: {ven} venda(s) em {vis} visitas ({100 * ven / max(vis, 1):.1f} %)".replace(".", ",") + (" — poucos dados" if vis < MIN_VISITAS else "") for g, (vis, ven) in ordem]
    aviso = "\nCom menos de 300 visitas por gatilho isso ainda pode ser sorte." if any(vis < MIN_VISITAS for vis, _ in p.values()) else ""
    return "O que está vendendo mais com você:\n" + "\n".join(linhas) + aviso


def lucro(t: str) -> str:
    def pega(*nomes) -> tuple[float, bool] | None:
        m = re.search(rf"\b(?:{'|'.join(nomes)})\s*(?:de|do|e|por|:|=)?\s*(?:r\$)?\s*{_N}\s*(%)?", t)
        return (_num(m.group(1)), bool(m.group(2))) if m else None
    custo, preco = pega("custo", "custa", "paguei", "compro por"), pega("preco", "vendo por", "venda", "vendo a", "vendo")
    if not custo or not preco or preco[0] <= 0:
        return "Me diga pelo menos o custo e o preço. Exemplo: «calcule o lucro: custo 20, preço 60, taxa 15%, frete 5, imposto 4%, anúncio 8»."
    pr = preco[0]
    gasto, det = custo[0], [f"custo {_brl(custo[0])}"]
    for nome, chaves in (("taxa", ("taxa", "comissao")), ("imposto", ("imposto",)), ("frete", ("frete",)), ("embalagem", ("embalagem",)), ("anúncio", ("anuncio",))):
        x = pega(*chaves)
        if x:
            val = pr * x[0] / 100 if x[1] else x[0]
            gasto += val
            det.append(f"{nome} {_brl(val)}")
    ad = pega("anuncio")
    sobra = pr - gasto
    max_ad = sobra + ((pr * ad[0] / 100 if ad[1] else ad[0]) if ad else 0.0)
    s = f"Preço {_brl(pr)} − ({' + '.join(det)}) = **{_brl(sobra)} de lucro por venda** (margem de {100 * sobra / pr:.0f} %)."
    if sobra <= 0:
        return s + " Você perde dinheiro (ou empata) em cada venda: aumente o preço, reduza o custo ou troque de produto."
    return s + f" Para não ter prejuízo, gaste no máximo {_brl(max_ad)} em anúncio por venda."


def parse(raw: str) -> str | None:
    t = T.norm(raw)
    if AD.match(raw):
        return "anuncio"
    if BOARD.search(t):
        return "placar"
    if PROFIT.search(t) and re.search(r"\d", t):
        return "lucro"
    if SOLD.match(t) or UNSOLD.match(t):
        return "simples"
    if VISITAS.search(t) and RES.search(t):
        return "resultado"
    return None


def handle(n, raw: str) -> dict | None:
    cmd = parse(raw)
    if not cmd:
        return None
    t = T.norm(raw)
    if cmd == "anuncio":
        return {"reply": anuncio(n, (AD.match(raw).group(1) or "").strip())}
    if cmd == "placar":
        return {"reply": placar(n)}
    if cmd == "lucro":
        return {"reply": lucro(t)}
    if cmd == "simples":
        return {"reply": resultado(n, VISITAS_SIMPLES, 2 if SOLD.match(t) else 0)}
    m = RES.search(t)
    vis = _num(VISITAS.search(t).group(1))
    return {"reply": resultado(n, vis, _num(m.group(2)) if m.group(2) else 0)}
