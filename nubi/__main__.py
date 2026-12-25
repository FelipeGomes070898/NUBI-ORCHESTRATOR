"""Nubi no terminal:  python -m nubi   (só CPU, sem painel, sem GPU)."""
from __future__ import annotations

import argparse
import os


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="nubi", description="Nubi — rede neural de picos (SNN) com aprendizado por reforço")
    ap.add_argument("--neurons", type=int, default=800, help="neurônios ao criar a Nubi pela 1ª vez (250 a 1000)")
    ap.add_argument("--study", default="", metavar="PASTA", help="estuda o código/README dessa pasta e sai")
    ap.add_argument("--say", default="", help="diz uma frase, mostra a resposta e sai")
    ap.add_argument("--home", default="", help="pasta do cérebro (ex.: uma pasta do Google Drive sincronizada)")
    ap.add_argument("--force", action="store_true", help="aprendizado FORÇADO: treina até acertar tudo que foi ensinado e sai")
    ap.add_argument("--lang", nargs="?", const="", default=None, metavar="ARQUIVO_OU_PASTA", help="treina a linguagem neural (opcional: com mais texto de .txt/.md de um arquivo ou pasta) e sai")
    ap.add_argument("--write", default="", metavar="TEMA", help="escreve algumas frases sobre o tema com a linguagem neural e sai")
    ap.add_argument("--eval", nargs="?", const="", default=None, metavar="BENCHMARK", help="avalia o aprendizado (acerto da rede, paráfrases, humor, linguagem) e sai; com um arquivo «frase -> rótulo», mede também nessas frases inéditas")
    ap.add_argument("--teach", default="", metavar="ARQUIVO", help="ensina em lote: um arquivo com «frase => resposta», «frase -> intenção» ou «fato: …» por linha, e sai")
    ap.add_argument("--train", nargs="?", const="", default=None, metavar="PASTA", help="treino completo: estuda a pasta (padrão: este projeto), força o aprendizado, treina a linguagem e avalia")
    ap.add_argument("--rebuild", action="store_true", help="recria a rede do zero e reensina tudo que ela sabia (use depois de mudar a codificação do texto ou as frases de fábrica) e sai")
    ap.add_argument("--synapses", type=int, default=7000, help="mínimo de sinapses ao criar a Nubi pela 1ª vez (a densidade sobe até chegar lá)")
    ap.add_argument("--somar", type=int, default=0, metavar="N", help="cria N sinapses oculta→saída de uma vez (onde há co-atividade) e sai")
    ap.add_argument("--crescer", type=float, default=0.0, metavar="MINUTOS", help="deixa a Nubi aumentar/podar as próprias conexões por reforço durante MINUTOS (só aceita o que melhora) e sai")
    ap.add_argument("--sessao", type=float, default=0.0, metavar="MINUTOS", help="sessão de treino cronometrada: tenta variações e só aceita o que melhora (use com --bench, --cego, --corpus, --log) e sai")
    ap.add_argument("--bench", default="", metavar="ARQUIVO", help="frases inéditas «frase -> rótulo» usadas para ESCOLHER o que a sessão aceita")
    ap.add_argument("--cego", default="", metavar="ARQUIVO", help="frases inéditas só para MEDIR no começo e no fim da sessão (nunca entram nas decisões)")
    ap.add_argument("--corpus", default="", metavar="ARQUIVO_OU_PASTA", help="texto em português extra para a linguagem neural durante a sessão")
    ap.add_argument("--log", default="", metavar="ARQUIVO", help="onde gravar o registro da sessão (além da tela)")
    ap.add_argument("--export", default="", help="salva o cérebro num .zip e sai")
    ap.add_argument("--import", dest="import_", default="", help="troca o cérebro por um .zip exportado")
    a = ap.parse_args(argv)
    from pathlib import Path
    from .brain import Nubi
    if a.home:
        os.environ["NUBI_HOME"] = str(a.home)
    if a.import_:
        n = Nubi.import_zip(a.import_)
        print(f"Cérebro importado: {n.summary()['neurons']} neurônios, {n.summary()['labels']} rótulos. Pasta: {n.dir}")
        return 0
    n = Nubi(n_neurons=max(250, min(1000, a.neurons)), min_synapses=max(7000, a.synapses))
    if a.export:
        print("Cérebro salvo em", n.export_zip(a.export))
        return 0
    sm = n.summary()
    print(f"Nubi: {sm['neurons']} neurônios, {sm['synapses']} sinapses, {sm['labels']} rótulos, {sm['cards']} trechos estudados. (dados em {n.dir})")
    if a.force:
        from .force import format_report
        print(format_report(n.force()))
        return 0
    if a.somar > 0:
        from .crescimento import somar
        from .force import curriculum
        k = somar(n, a.somar, curriculum(n))
        n.save()
        print(f"Criei {k} sinapses: agora são {n.net.synapses}. Rode --force para treiná-las e --eval para conferir se ajudou.")
        return 0
    if a.crescer > 0:
        from .sessao import sessao
        r = sessao(n, a.crescer, bench=a.bench or None, cego=a.cego or None, log=lambda m: print(m, flush=True), acts=["crescer"], min_round_seconds=20.0)
        print(f"Conexões agora: {n.net.synapses}")
        return 0
    if a.sessao > 0:
        from .sessao import sessao
        logf = open(a.log, "a", encoding="utf-8") if a.log else None

        def say(msg):
            print(msg, flush=True)
            if logf:
                logf.write(msg + "\n")
                logf.flush()
        try:
            sessao(n, a.sessao, bench=a.bench or None, cego=a.cego or None, corpus=a.corpus or None, log=say)
        finally:
            if logf:
                logf.close()
        return 0
    if a.rebuild:
        r = n.rebuild()
        print(f"Cérebro recriado: {r['replayed']} exemplos reensinados, {r['labels']} rótulos, {r['cards']} trechos, {r['seconds']} s. Cópia antiga: {r['backup'] or '—'}")
        f = r.get("forced") or {}
        if f:
            print(f"  Aprendizado forçado: acerto só da rede {round(f['before'] * 100)} % → {round(f['after'] * 100)} %, paráfrases inéditas {round(f['generalization_after'] * 100)} %")
        return 0
    if a.eval is not None:
        from .evaluate import evaluate, format_eval
        print(format_eval(evaluate(n, a.eval or None)))
        return 0
    if a.teach:
        from .evaluate import format_teach, teach_file
        print(format_teach(teach_file(n, Path(a.teach))))
        return 0
    if a.train is not None:
        from .evaluate import evaluate, format_eval
        from .force import format_report
        from .source import default_root
        before = evaluate(n)
        print("Antes:", format_eval(before).splitlines()[1])
        r = n.study(Path(a.train) if a.train else default_root())
        print(f"  Estudo: {r['stage']}: {r.get('cards', 0)} trechos lidos, {r.get('trained', 0)} usados no treino, {r.get('seconds', 0)} s")
        print("  " + format_report(n.force()).replace("\n", "\n  "))
        r = n.train_language(epochs=60)
        print("  " + (r.get("msg", "") if not r.get("ok") else f"Linguagem neural: {r['tokens']} palavras, vocabulário {r['vocab']}, {r['epochs']} épocas, perplexidade de validação {r['val_ppl']}."))
        n.save()
        print(format_eval(evaluate(n)))
        return 0
    if a.lang is not None:
        extra = []
        if a.lang:
            src = Path(a.lang)
            for f in ([src] if src.is_file() else sorted(list(src.rglob("*.txt")) + list(src.rglob("*.md")))):
                extra.append(f.read_text(encoding="utf-8", errors="replace"))
        n.corpus_extra = extra
        r = n.train_language(epochs=60)
        print(r if not r.get("ok") else f"Linguagem neural: {r['tokens']} palavras, vocabulário {r['vocab']}, {r['epochs']} épocas, perplexidade de treino {r['train_ppl']}, de validação {r['val_ppl']}.")
        return 0
    if a.write:
        if n.lm is None:
            n.train_language(epochs=60)
        print(n.speak(a.write) or "Ainda não tenho texto para treinar a linguagem (use --study PASTA ou --lang ARQUIVO).")
        return 0
    if a.study:
        r = n.study(Path(a.study))
        print(f"  {r['stage']}: {r.get('cards', 0)} trechos lidos, {r.get('trained', 0)} usados no treino, {r.get('seconds', 0)} s")
        return 0
    if a.say:
        print(n.chat(a.say)["reply"])
        return 0
    print("Fale com a Nubi (Enter vazio sai). Ensine: «aprenda: frase => resposta». Corrija: «errado» / «certo».")
    while True:
        try:
            t = input("você> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not t:
            break
        print("nubi>", n.chat(t)["reply"])
    n.save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
