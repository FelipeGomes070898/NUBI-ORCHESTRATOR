"""Corretor de digitação da Nubi: entende «sitema», «bomdia», «hojjje», «vc», sem ser chato.

O que ele faz, em ordem de discrição:

1. **Abreviações** de chat («vc», «kem», «pq», «tbm») viram a palavra inteira, em silêncio.
2. **Letras repetidas e trocadas** («boaa», «diaa», «tardee», «sitema», «estdue») viram a palavra conhecida mais parecida.
3. **Palavras coladas** («bomdia», «attarde») são separadas em duas palavras conhecidas.

Só corrige palavra que NÃO existe no vocabulário dela nem na lista de palavras comuns do português, só troca por palavra que existe, nunca mexe em
palavra de 1 a 2 letras (fora as abreviações) nem em nome próprio no meio da frase, e só aceita um candidato quando ele é claramente o melhor.
Quem decide o que fazer com a correção (usar em silêncio, avisar, perguntar «você quis dizer…?») é ``actions._understand``.
"""
from __future__ import annotations

import re
from collections import Counter

from . import text as T

ABREV = {"vc": "você", "vcs": "vocês", "kem": "quem", "pq": "porque", "tbm": "também", "tb": "também", "blz": "beleza", "obg": "obrigado", "vlw": "valeu",
         "td": "tudo", "mt": "muito", "mto": "muito", "hj": "hoje", "q": "que", "n": "não", "oq": "o que", "pfv": "por favor", "pf": "por favor", "msm": "mesmo",
         "qdo": "quando", "qnd": "quando", "dnv": "de novo", "cmg": "comigo", "ctz": "certeza", "sdds": "saudades", "ngm": "ninguém", "fds": "fim de semana"}

# Palavras comuns do português que a Nubi pode nunca ter lido: servem para NÃO corrigir o que está certo e para corrigir o que está quase certo.
COMUNS = """consigo consegue conseguem conseguir fraco fraca fracos fracas forte fortes carrinho encheu encheram embora sumiu brinde peça peças mercadoria revender oferta ofertas dinheiro ganho ganhar perder perdendo perco comprador compradora vendedor vendedora cliente clientes loja lojas lojinha marca marcas estoque entrega entregas frete taxa taxas imposto lucro margem caro cara caros caras barato barata baratos baratas gastar gasto gastos pago paga pagar pagamento boleto cartão parcela parcelas desconto descontos promoção cupom garantia troca devolver devolução defeito embalagem público anúncio anúncios propaganda campanha tráfego visita visitas clique cliques venda vendas compra compras comprar confiança confiar confia medo dúvida dúvidas desejo motivo motivos razão emoção mente gatilho gatilhos escassez urgência curiosidade autoridade reciprocidade depoimento depoimentos avaliação comentário comentários seguidor seguidores perfil postagem foto fotos fotografar tênis roupa roupas camisa camiseta sapato sapatos bolsa relógio caneca perfume bijuteria brinquedo brinquedos comida bolo doces artesanato sobrou sobra barateza passo passos percorre foram fomos eram frança brasil portugal espanha itália alemanha inglaterra japão china argentina escolho escolher escolha comparar compensa vale antiético ético honesto honesta mentir mentira enganar golpe golpes falso falsa seguro segura senha senhas hoje amanhã ontem agora depois antes sempre nunca ainda já tarde noite manhã dia dias hora horas minuto semana mês ano anos cedo logo
bom boa bem mal muito pouco mais menos tudo nada algo alguém ninguém todo toda todos todas outro outra outros qualquer cada mesmo mesma
fazer faz faço fiz fazendo feito dizer diz disse falar fala falei ver vejo vi olhar olha ir vai vou fui vem vir venho ter tem tenho tinha ser sou foi era
estar está estou estava ficar fica fiquei saber sei sabe soube querer quero quer queria poder posso pode podia dar dá dei pegar pega abrir abre fechar fecha
começar começa terminar termina parar para pare esperar espera continuar continua tentar tenta usar usa mostrar mostra ajudar ajuda ensinar ensina aprender aprende
pessoa gente amigo amiga casa trabalho tempo vez vezes coisa coisas lugar vida mundo nome número mão mãos olho olhos cabeça corpo cidade país rua carro
comida água café pão leite almoço jantar comer beber dormir acordar cozinha mesa porta janela telefone celular computador internet tela mouse teclado
música filme jogo livro foto imagem texto palavra frase conversa pergunta resposta problema solução ideia projeto arquivo pasta lista dinheiro preço
segunda terça quarta quinta sexta sábado domingo janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro
sim não talvez claro certo errado obrigado obrigada desculpa favor olá oi tchau valeu beleza tranquilo joia
onde quando como porque porquê quanto quantos quanta qual quais quem aqui ali lá então porém contudo também apenas somente até desde durante entre
abra abre feche clique clica digite digita permitir permito autorizo revogar bloquear bloqueie macro macros grave aprenda rode execute inicie lance calculadora navegador notepad terminal arquivos real simulado
primeiro segundo terceiro último próximo novo nova velho grande pequeno melhor pior fácil difícil rápido lento cheio vazio aberto fechado ligado desligado""".split()

GLUE = {"bom", "boa", "boas", "ola", "como", "qual", "quais", "quem", "quero", "pode", "faca", "faz", "mostre", "mostra", "liste", "crie", "abra", "feche",
        "meu", "meus", "seu", "onde", "quando", "tudo", "muito", "obrigado", "ate", "tenho", "estou", "esta"}
_WORD = re.compile(r"[A-Za-zÀ-ÿ]+")
_PT_VOWELS = "aeiou"


def dist(a: str, b: str, limit: int) -> int:
    """Distância de Damerau-Levenshtein (insere, apaga, troca, inverte vizinhas). Devolve ``limit + 1`` se passar do limite."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            c = 0 if a[i - 1] == b[j - 1] else 1
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + c)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                v = min(v, prev2[j - 2] + 1)
            cur[j] = v
        prev2, prev = prev, cur
    return prev[-1] if prev[-1] <= limit else limit + 1


def squeeze(w: str) -> str:
    """Tira letras repetidas além de uma («hojjje» → «hoje», «tardee» → «tarde»)."""
    return re.sub(r"(.)\1+", r"\1", w)


def _stem_s(w: str) -> str:
    """Mesma regra de ``text.tokens``: plural em «s» sai (o vocabulário da rede guarda «projeto», não «projetos»)."""
    return w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w


class Lexico:
    """Vocabulário que a Nubi conhece (com contagens) + palavras comuns, e como cada palavra se escreve (com acento)."""

    def __init__(self, n=None):
        self.freq: Counter = Counter()
        self.surface: dict[str, str] = {}
        self.stop = {T.norm(w) for w in T.STOP}
        if n is not None:
            for f, c in n.df.items():
                if "_" not in f and not f.startswith("p:"):
                    self.freq[f] = int(c) + 1
            surf: dict[str, Counter] = {}
            texts = [c["title"] + " " + c["text"] for c in n.cards] + [e[0] for e in n.examples] + [l.get("response", "") for l in n.labels]
            from .actions import INTENTS
            texts += [p for _d, ps in INTENTS.values() for p in ps]
            for tx in texts:
                for w in _WORD.findall(tx):
                    tok = T.tokens(w, keep_stop=True)
                    if tok:
                        surf.setdefault(tok[0], Counter())[w.lower()] += 1
            for t, c in surf.items():                                         # palavra que está num texto que ela leu existe: não é erro de digitação
                self.freq[t] = max(self.freq[t], sum(c.values()))
            self.surface = {t: c.most_common(1)[0][0] for t, c in surf.items()}
        for w in COMUNS:
            tok = T.tokens(w, keep_stop=True)
            if tok:
                self.freq[tok[0]] = max(self.freq[tok[0]], 1)
                self.surface.setdefault(tok[0], w)
        self.valid = set(self.freq) | self.stop

    def show(self, token: str) -> str:
        return self.surface.get(token, token)

    def best(self, w: str, limit: int) -> str | None:
        """Palavra conhecida claramente mais parecida com ``w`` (ou ``None``). ``w`` já vem normalizada e sem plural."""
        variants = {w, squeeze(w)}
        found: list[tuple[int, int, int, str]] = []                          # (distância, 1ª letra diferente, -frequência, palavra)
        for cand in self.freq:
            if len(cand) < 3 or abs(len(cand) - len(w)) > limit + 1:
                continue
            if len(cand) < 5 and squeeze(w) != cand and sorted(w) != sorted(cand):                          # palavra curta só vira outra se for letra repetida («boaa») ou letras trocadas («crei»); «bora» não vira «boa»
                continue
            d = min(dist(v, cand, limit) for v in variants)
            if d <= limit:
                found.append((d, int(cand[0] != w[0]), -self.freq[cand], cand))
        for cand in self.stop:                                                # palavras vazias como «para», «sobre» também podem ser o alvo
            if len(cand) >= 5 and cand not in self.freq:
                d = min(dist(v, cand, 1) for v in variants)
                if d <= 1:
                    found.append((d, int(cand[0] != w[0]), -1, cand))
        if not found:
            return None
        found.sort()
        top = found[0]
        for other in found[1:]:
            if other[:2] == top[:2] and other[3] != top[3] and -other[2] * 2 > -top[2]:     # empate real: melhor não adivinhar
                return None
        return top[3]

    def split(self, w: str) -> tuple[str, str, int] | None:
        """Palavra colada em duas conhecidas («bomdia» → bom dia; «attarde» → a tarde, com uma letra corrigida)."""
        best: tuple[int, int, str, str] | None = None
        for i in range(1, len(w)):
            left, right = w[:i], w[i:]
            if len(left) < 3 or len(right) < 3 or left not in GLUE:      # «queda» não é «que da», «sobremesa» não é «sobre mesa»: só separa começos comuns de frase
                continue
            cost, ok, parts = 0, True, []
            for part in (left, right):
                if part in self.valid:
                    parts.append(part)
                elif len(part) >= 4 and (c := self.best(part, 1)):
                    parts.append(c)
                    cost += 1
                else:
                    ok = False
                    break
            if ok:
                score = (cost, -(self.freq[parts[0]] + self.freq[parts[1]]))
                if best is None or score < (best[0], best[1]):
                    best = (score[0], score[1], parts[0], parts[1])
        return (best[2], best[3], best[0]) if best else None


def corrigir(text: str, lex: Lexico, aceitas: dict | None = None, recusadas: set | None = None) -> tuple[str, list[dict]]:
    """Devolve (texto corrigido, mudanças). Cada mudança: ``{"de", "para", "tipo"}`` com tipo ``abrev``, ``aceita``, ``ortografia`` ou ``cola``."""
    aceitas, recusadas = aceitas or {}, recusadas or set()
    out, changes, last = [], [], 0
    first = True
    for m in _WORD.finditer(text):
        w = m.group(0)
        wn = T.norm(w).lower()
        start_of_sentence = first or text[:m.start()].rstrip()[-1:] in ".!?"
        first = False
        new, tipo = None, ""
        if wn in ABREV:
            new, tipo = ABREV[wn], "abrev"
        elif wn in aceitas:
            new, tipo = aceitas[wn], "aceita"
        elif len(wn) >= 3 and wn not in recusadas:
            core = _stem_s(wn)
            if wn in lex.valid or core in lex.valid:
                pass
            elif w[:1].isupper() and not start_of_sentence:                      # nome próprio no meio da frase: deixa como está
                pass
            else:
                limit = 1 if len(core) <= 6 else 2
                cand = lex.best(core, limit)
                if cand:
                    new, tipo = lex.show(cand), "ortografia"
                elif (sp := lex.split(wn)):
                    new, tipo = f"{lex.show(sp[0])} {lex.show(sp[1])}", "cola"
        if new and T.norm(new).lower() != wn:
            if w[:1].isupper():
                new = new[:1].upper() + new[1:]
            out.append(text[last:m.start()])
            out.append(new)
            last = m.end()
            changes.append({"de": w, "para": new, "tipo": tipo})
    out.append(text[last:])
    return "".join(out), changes
