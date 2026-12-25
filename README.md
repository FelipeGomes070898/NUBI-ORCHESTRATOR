# Nubi — projeto pessoal

Extraída do **Archive Studio AI** em 01/11/2026. Roda **sozinha**, só com CPU (Python 3.10+, `numpy` e `httpx`). O **cérebro já treinado vai junto**, na pasta `cerebro/`: é só descompactar e rodar (para usar outra pasta: `--home` ou `NUBI_HOME`).

```bash
pip install -r requirements.txt
python -m nubi                      # conversa no terminal
python -m nubi --say "oi"           # uma frase e sai
python -m nubi --train              # TREINO COMPLETO: estuda este projeto, força o aprendizado, treina a linguagem e avalia
python -m nubi --train PASTA        # o mesmo, estudando outra pasta (o código/README do seu projeto)
python -m nubi --teach licoes/nubi.txt  # ensina em lote: um arquivo com uma lição por linha (veja abaixo)
python -m nubi --eval               # boletim: quanto ela acerta (rede sozinha, paráfrases inéditas, humor, linguagem)
python -m nubi --eval licoes/benchmark_cego.txt  # + acerto em frases inéditas escritas à mão («frase -> rótulo»)
python -m nubi --rebuild            # recria a rede do zero e reensina tudo que ela sabia (depois de mudar a codificação ou as frases de fábrica)
python -m nubi --study PASTA        # estuda o código/README de uma pasta
python -m nubi --force              # aprendizado FORÇADO: treina até acertar tudo que ela já foi ensinada
python -m nubi --lang [ARQUIVO|PASTA]  # treina a linguagem neural (opcional: com mais texto .txt/.md seu)
python -m nubi --write "rede neural"   # ela escreve frases sobre o tema com a linguagem neural
python -m nubi --home ~/Drive/nubi  # cérebro numa pasta sua (ex.: Drive sincronizado)
python -m nubi --export cerebro.zip # / --import cerebro.zip: leva o cérebro para outro computador
python -m nubi --sessao 60          # sessão de treino cronometrada (60 min) com checkpoints; só aceita o que melhora
python -m nubi --crescer 10         # ela mesma cria/poda conexões por reforço (10 min); --synapses N cria um cérebro novo mais denso
pytest                              # 90+ testes (~17 min: cada cérebro novo treina o humor por reforço)
```

## Como treiná-la (o ciclo)

1. **Ensine.** No chat («aprenda: frase => resposta», «aprenda que …», «quando eu disser X faça status») ou em lote com um arquivo de lições:

   ```text
   # licoes/minhas.txt — uma lição por linha
   como exporto o cérebro => Rode python -m nubi --export cerebro.zip …
   tchau -> saudacao
   fato: a Nubi roda só com CPU
   ```

   `frase => resposta` ensina uma resposta (gasta um dos 50 rótulos da rede), `frase -> intenção` ensina que a frase significa uma intenção dela
   (`saudacao`, `ajuda`, `status`, `quem_e`, `estudar`, `falar`…) e `fato: …` guarda um fato que ela encontra depois (não gasta rótulo). Linhas com `#` são comentários.
   `python -m nubi --teach licoes/minhas.txt`. O arquivo `licoes/nubi.txt` é o exemplo que já foi ensinado ao cérebro desta pasta.
2. **Force.** `python -m nubi --force` (ou «force o aprendizado» no chat) treina até a rede de picos acertar sozinha o que foi ensinado. Com muita lição nova pode precisar de duas rodadas (cada uma tem 120 s de limite).
3. **Meça.** `python -m nubi --eval` (ou «avalie-se») mostra o acerto só com a rede, com rede + memória de padrões, em paráfrases que ela nunca viu, o humor e a linguagem. Compare antes e depois; se piorou, importe o cérebro anterior ou corrija com «errado»/«certo».
   **Cuidado com o número fácil:** as «paráfrases inéditas» do `--eval` são geradas dos próprios exemplos (tirar uma palavra, trocar a ordem) e dão ~70 %. Frases realmente novas, escritas por uma pessoa, são bem mais difíceis: por isso existem `licoes/benchmark.txt` (para ajustar) e `licoes/benchmark_cego.txt` (só para medir; não ajuste olhando para ele). Escreva o seu próprio com suas frases.
4. **Dê texto.** `python -m nubi --lang PASTA_COM_TXT_MD` treina a linguagem neural com o seu texto em português; a perplexidade de validação cai conforme o corpus cresce.

`--train` faz 1 (estudo do código), 2, 4 e 3 de uma vez. Se mudar a codificação do texto ou as frases de fábrica, `--rebuild` recria a rede e reensina tudo (guarda uma cópia da pasta antiga). Estado do cérebro desta pasta (12/2026): 320 exemplos ensinados (196 frases de partida + lições), 40 rótulos, 94 trechos, 69 mil sinapses.
Acerto no que foi ensinado: só a rede **82 %**, rede + memória **99 %**; humor **86 %**; linguagem com perplexidade de validação 185.

| Frases inéditas escritas à mão (só intenções) | Cérebro original | Agora |
|---|---|---|
| Conjunto de ajuste (55 frases), rede + memória | 42 % | **62 %** |
| Conjunto cego (30 frases), rede + memória | 33 % | **63 %** |
| Conjunto cego (30 frases), só a rede | 20 % | **50 %** |

O ganho veio de mais frases de partida por intenção e dos radicais das palavras («treine/treino/treinar» compartilham picos). Ainda erra frases de poucas
palavras e pedidos muito diferentes dos exemplos: a rede só generaliza entre palavras que aparecem no treino, então o que mais ajuda é ensinar mais jeitos de pedir a mesma coisa.
Se os 50 rótulos acabarem, as respostas ensinadas passam a ser guardadas como cartões de texto (a busca acha por palavras parecidas) em vez de dar erro.

No chat: «force o aprendizado» · «treine a linguagem» · «avalie-se» · «fale sobre …» · «continue: …».

## Entende erros de digitação, aprende sozinha, mexe em apps e tem sentidos (novo)

**Erros de digitação.** «hojjje», «sitema», «boaa tardee», «bomdia», «vc», «kem» são entendidos (`nubi/corretor.py`): a Nubi troca por palavras que ela conhece (distância de edição,
letras repetidas, palavras coladas) *antes* de pensar. É **moderada**: corrige em silêncio, só avisa («entendi X como Y») no máximo a cada 5 mensagens e nunca repete o mesmo aviso;
se você disser «não, eu quis dizer…» ela nunca mais mexe naquela palavra; depois de 2 «não entendi» seguidos ela mostra opções. «Para de me corrigir» / «pode me corrigir» liga e desliga os avisos.
Só corrige para palavras que ela já conhece: uma palavra nova precisa ser ensinada (`--teach`). Medido com erros inseridos nas frases do conjunto de ajuste: 30 % → 48 % de acerto (sem erro: 50 %).

**Aprendizado por reforço implícito** (`nubi/implicito.py`): ela aprende sem você pedir, lendo a sua reação. Reformulou o pedido logo depois? A resposta anterior enfraquece e a frase antiga é
ensinada com o significado novo. Repetiu igualzinho? Não resolveu. Seguiu em frente depois de uma resposta segura? Reforço fraco e com teto (para não reforçar um erro que você só ignorou).
Pergunte «o que você aprendeu sozinha?» para ver os últimos casos.

**Crescimento de conexões por reforço** (`nubi/crescimento.py`): a Nubi aumenta (e poda) as próprias sinapses sozinha. Cada rodada é uma ação de um bandido de reforço com cinco braços — `nada` (controle),
`ih` (entrada→oculta), `hh` (oculta→oculta), `ho` (oculta→saída) e `podar` — e a **recompensa é o ganho medido na nota de seleção** (a mesma da `--sessao`), com um pequeno custo por conexão criada.
As sinapses novas nascem onde os neurônios disparam juntos nos exemplos (na saída: ligam os ocultos ativos ao rótulo certo). Se a nota não sobe, a estrutura volta ao que era; o que o bandido aprendeu fica.
Como usar: `python -m nubi --crescer 10 --bench licoes/benchmark.txt` (10 min), ação `crescer` dentro de `--sessao`, ou no chat «cresça», «quantas conexões você tem?», «limite de conexões 200 mil», «pode crescer sozinha».
Quando ela erra bastante (reformulações e repetições que o reforço implícito percebe) ela **oferece** crescer, no máximo uma vez a cada 50 mensagens; com «pode crescer sozinha» ela cresce por conta própria (~1 min).
Limite padrão: 150 mil conexões; teto físico: todas as ligações possíveis (359 mil com 800 neurônios, 562 mil com 1000). `--synapses N` cria um cérebro novo já mais denso.
**Resultado honesto (sessão real de 10 min no cérebro treinado, 34 rodadas):** 13 aceitas — 12 podas e 1 criação de conexões oculta→saída; as conexões foram de 69.412 para 67.876 (ela **podou mais do que criou**),
a nota de ajuste foi de 65,85 para 66,10 e o conjunto cego ficou igual (64 %, age certo 11/12). O reforço aprendeu que criar `ih`/`hh` piora a nota (valores −1,9 e −1,4), que `ho` é neutro (−0,05) e que podar é levemente bom (+0,04).
Ou seja: o mecanismo funciona e é seguro (nunca fica pior), mas hoje o gargalo é a generalização para frases novas, não o número de conexões; não espere salto de acerto só por crescer. Uma versão com retreino completo a cada rodada foi testada e piorou
(o retreino sozinho já desfazia o polimento de 65 min), por isso ele vem desligado (`crescimento.TREINO["ligado"]`).

**Controle de apps** (`nubi/apps.py`): «abra a calculadora», «clique em 7», «digite: …», «o que está na tela», «feche …», macros («aprenda macro soma: abrir calculadora; clicar 2; clicar +; clicar 3; clicar =; ver» → «rode macro soma»).
Por padrão roda num **desktop simulado** (seguro, serve para treinar). O **modo real** (`ativar modo real`) controla o seu computador e precisa de `pip install pyautogui mss pytesseract pillow` + Tesseract e de uma tela;
«diagnóstico do computador» diz o que falta. Travas fixas (não aprendidas): pede confirmação antes de fechar/clicar/digitar e de abrir app novo; só fecha o que ela mesma abriu; «**para tudo**» interrompe e bloqueia até «pode retomar»;
máximo de 20 passos por macro; recusa telas de login/senha/pagamento; registra tudo em `acoes.log`; confere o resultado olhando a tela depois de cada ação e guarda a taxa de acerto por app.
O modo real **não foi testado num computador de verdade** (o ambiente de desenvolvimento não tem tela): comece com apps inofensivos.

**Voz, audição e visão** (`nubi/sentidos.py`): «ativar voz» (ela fala as respostas; `pyttsx3` ou `espeak-ng`), «me ouça» (grava 6 s, transcreve em português e trata como mensagem; `sounddevice` + `faster-whisper`),
«ativar câmera» → «olhe a câmera». **Reconhecimento de rosto é opcional e só com a sua autorização**: «autorizo reconhecer meu rosto» → «cadastre meu rosto como Felipe» → «quem sou eu?».
Tudo local; microfone/câmera só ligam quando você pede, uma vez; nenhuma foto nem áudio é guardado (só um vetor do rosto em `rostos.npz`); «esqueça meu rosto» apaga tudo.
O descritor de rosto padrão (LBP) é simples: serve para um dono em luz parecida e é só um palpite (com `pip install face_recognition` fica bem melhor). Quando você comprar a câmera, diga «diagnóstico dos sentidos».
Voz, câmera e microfone só foram testados com aparelhos simulados.

## Vende na internet (novo)

`licoes/vendas.txt` ensina a ela como a internet funciona, como vender online e por que as pessoas compram (56 perguntas com várias formas cada). No chat:

* «como vender na internet», «o que é prova social», «o cliente disse que está caro»… responde com o que aprendeu. Se a pergunta só se parece com uma ensinada, ela diz como entendeu; se está em dúvida, mostra as três mais próximas.
* «crie um anúncio de caneca térmica por R$ 60 para quem trabalha fora, mantém o café quente por 6 horas»: rascunho com um gatilho. O que só você sabe fica entre [colchetes]; ela não inventa depoimento, estoque nem prazo.
* «teve 200 visitas e 4 vendas», «vendeu», «não vendeu»: **aprendizado por reforço** (amostragem de Thompson) de qual gatilho funciona com o seu público. «Qual gatilho vende mais?» mostra o placar e avisa quando há poucos dados.
* «calcule o lucro: custo 20, preço 60, taxa 15%, frete 5, anúncio 8»: lucro, margem e o máximo a gastar em anúncio.

**Ensinar um assunto inteiro.** Num arquivo de lições, depois de `assunto: id | Nome` cada linha `pergunta | outra forma => resposta` vira um texto achado pela pergunta, e o assunto inteiro gasta **um** dos 50 rótulos da rede.
`sinonimos: zap, whatsapp, wpp` diz quais palavras valem o mesmo. A rede só aprende a reconhecer o assunto no próximo treino; ensinar não mexe nas sinapses, porque ensinar 168 perguntas direto nelas derrubou o acerto antigo de 74 % para 13 %.

**Criar sinapses de uma vez**: `python -m nubi --somar 3000` ou «aumente suas sinapses em 3000». Elas precisam de treino para servir.

Resultado medido (cérebro desta pasta, 72.501 sinapses, +3.089 em relação ao anterior; semente escolhida pelo conjunto de ajuste, exigindo humor ≥ 80 %):

| medida | antes | depois |
|---|---|---|
| vendas, frases de ajuste (`licoes/benchmark_vendas.txt`) | 0/20 | 14/20 |
| vendas, frases **cegas** | 0/22 | 8/22 (respondeu 12; nas outras 10 não respondeu com uma lição) |
| conjunto de ajuste geral | 66,7 % | 69,7 % |
| conjunto cego geral (36 frases) | 63,9 % | 58,3 % (2 frases a menos) |
| humor | 86 % | 86 % |

Ou seja: ela responde bem ao que foi ensinado e a frases próximas; perguntas feitas com palavras bem diferentes ainda escapam. O remédio é acrescentar formas de perguntar e sinônimos em `licoes/vendas.txt`.

**Milhões de sinapses?** Com 800 neurônios o máximo físico é 359.400, e com 1000 (o limite do código) é 561.750. Uma rede experimental de 2000 neurônios e 1,2 milhão de sinapses levou 789 ms por frase, contra 55 ms na atual, e teria de ser treinada do zero.
Nas medidas daqui, sinapse a mais sozinha não aumentou acertos: exemplos e treino aumentaram.

## Aprendizado forçado e linguagem neural (novo)

**Aprendizado forçado** (`nubi/force.py`). O ensino normal mostra cada exemplo poucas vezes; com muita coisa ensinada um exemplo corrigido estraga outro.
O modo forçado monta o **currículo** (tudo que foi ensinado, agora salvo em `mind.json` como `examples`, mais as intenções de fábrica e os cartões estudados) e
**paráfrases** de cada exemplo, prova a rede **só com os picos** (sem a memória de padrões) e repete a regra de erro com margem sobre todos os exemplos, em lotes,
por centenas de épocas. Se a saída esparsa não consegue separar tudo, a rede **cresce** (`SpikingNet.grow_readout`, sinaptogênese: de 20 % a 100 % de conectividade
oculta→saída). Depois um polimento reforça o que a prova real ainda erra e guarda a melhor versão. O humor (reforço) não é tocado e é conferido no fim.
A generalização é medida com paráfrases que **nunca** entram no treino.

Medido neste projeto (800 neurônios, 186 exemplos): acerto só com a rede de picos **33 % → 96 %**; paráfrases inéditas **36 % → 79 %**; humor 86 % → 86 %; ~30 s.
Ela ainda erra frases de 2 palavras muito parecidas com outras (ex.: «boa noite») e paráfrases muito diferentes: o forçado não faz milagre sobre o que a codificação não separa.

**Linguagem neural** (`nubi/lang.py`). Um modelo de linguagem em palavras, só numpy: 3 palavras de contexto → embeddings → camada oculta tanh → softmax (Adam, parada
antecipada na validação), misturado na geração com um trigrama contado no mesmo texto; gera vários candidatos e fica com o mais provável. O corpus é o que ela
estudou, os fatos e as respostas que você ensinou, mais qualquer texto seu (`--lang ARQUIVO`). **Limite honesto:** com o corpus de um projeto pequeno (~2 mil palavras)
ela escreve frases que lembram o material, às vezes truncadas ou sem sentido; não responde com fatos confiáveis (para isso há a busca nos cartões e o provedor).
Quanto mais texto em português você der, melhor. Salvo em `lm.npz`, incluído no `--export`/`--import`.

Launchers: `tools/iniciar_nubi_windows.bat` e `tools/iniciar_nubi_mac_linux.sh`. Provedor de IA opcional (OmniRoute, LM Studio, Ollama, OpenRouter…):
`NUBI_PROVIDER_URL`, `NUBI_PROVIDER_MODEL`, `NUBI_PROVIDER_KEY`, `NUBI_PROVIDER_MODE` (`off` | `auto` | `sempre`).

## O que mudou ao tirá-la do Archive Studio

* `nubi/_compat.py` substitui o que ela pegava emprestado do sistema (pasta de dados, configurações por variável de ambiente, `Criteria`, `similarity`).
* **Sem painel web** (aba 🧠 Nubi) e **sem as ações que mexiam no sistema** («criar vídeo», «descobrir vídeos»): essas dependiam do Archive Studio. O código das ações continua em `nubi/actions.py`
  e responde que precisa do painel quando ele não existe. As frases de treino embutidas ainda falam do Archive Studio; troque os rótulos em `nubi/actions.py` (`INTENTS`) pelos do seu projeto.
* O estudo (`source.py`) lê qualquer pasta: `README.md`, módulos `.py` e, se existir, a estrutura `archive_studio/` (pula `.venv/`, `__pycache__/` e pastas ocultas). Sem pasta, estuda este projeto.
* `nubi/evaluate.py` (novo): avaliação (`--eval`, «avalie-se») e ensino em lote por arquivo (`--teach`); `--train` encadeia tudo.

## Como foi feita (documentação original)

## 🧠 Nubi — a IA do sistema (rede neural de picos)

A **Nubi** é uma rede neural de picos (**SNN**, *spiking neural network*) que mora dentro do sistema e funciona só com **CPU**, no seu PC e no Colab
(`python -m archive_studio nubi` conversa com ela no terminal, sem painel). Fica na aba **🧠 Nubi** do painel.

* **Fica atualizada sozinha:** se o código/README mudou desde o último estudo, a Nubi **reestuda o sistema em segundo plano** quando é aberta (só se ela já tinha estudado antes; `NUBI_AUTOSTUDY=0` desliga). Assim ela conhece os recursos novos (formatos, cartum, animação…) sem você clicar em «Estudar».
* **Neurônios e sinapses:** de **250 a 1000 neurônios** (padrão 800; `NUBI_NEURONS` muda na criação) e **mais de 7000 sinapses** (o padrão tem ~33 mil).
  Camadas: entrada (palavras da frase + 8 sensores do sistema) → camada oculta recorrente (80 % excitatória, 20 % inibitória) → saída (uma população por rótulo).
  Cada neurônio é do tipo *integra-e-dispara com vazamento*: **acumula carga elétrica, a carga vaza com o tempo e ele DISPARA quando atinge o limiar**,
  volta ao repouso e fica um instante refratário; o limiar se adapta (homeostase).
* **Aprende a qualquer momento**, de quatro jeitos: **(1) ensino** — «aprenda: frase => resposta», «quando eu disser X faça status», «aprenda que …»
  (regra local de erro nas sinapses oculta→saída, poucas apresentações); **(2) reforço** — “certo/errado/👍/👎”, confirmar ou cancelar uma ação: o
  sinal de recompensa vira mudança de peso por **STDP modulado por recompensa** (traço de elegibilidade) e por gradiente de política; **(3) STDP** a cada frase;
  **(4) estudar o código-fonte** — o botão **📚 Estudar o código-fonte** (ou «estude o código») lê módulos, funções, rotas da API, o README e as telas,
  cria ~700 trechos de conhecimento e treina a rede para saber de que assunto cada pergunta trata. Reestudar é incremental.
* **Memória associativa de padrões de picos:** cada exemplo aprendido guarda a “assinatura” de picos que ele provocou na camada oculta; a decisão final
  soma a saída da rede com a semelhança a essas assinaturas (aprende de 1 exemplo só e esquece o exemplo que levou a um erro).
* **O que ela faz:** responde sobre o sistema com trechos reais do código/README («como funciona a miniatura?»), diz o estado do Maestro e das produções,
  lista projetos, dá ideias de miniatura, **cria vídeos** («crie um vídeo sobre …» → ela pede confirmação), estuda o código e responde o que você ensinou.
  O **humor** (ALERTA / COMEMORAR / OBSERVAR / DESCANSAR) vem dos sensores (erro, sucesso, produção rodando, silêncio…) e foi aprendido **por reforço**.
  O painel desenha o “cérebro” ao vivo: os neurônios que dispararam na última frase, quadro a quadro.
* **Provedores (OmniRoute e outros):** em **🔌 Provedores de IA** aponte a Nubi para qualquer endpoint compatível com OpenAI — o **OmniRoute** (que junta
  muitos provedores num endereço só; porta e chave conforme a sua instalação), LM Studio, Ollama, OpenRouter… Modo **Automático** consulta quando a rede não
  sabe; **Sempre** consulta em toda pergunta de assunto. Se você disser «certo», ela **aprende a resposta** e passa a responder sozinha sem consultar de novo.
  Vai para o provedor só a sua pergunta e trechos do código/README (nunca a chave nem arquivos de projeto); a chave fica só no servidor. No Colab o
  provedor precisa de um endereço acessível de lá (`localhost` seria o próprio Colab). O mesmo endereço serve para o LLM de roteiros em **Sistema → LLM
  compatível com OpenAI**.
* **Limites honestos:** é uma rede pequena que **associa padrões e escolhe ações** — não é um modelo de linguagem e não escreve textos livres (para isso existe o
  provedor). Acerta quase tudo que foi ensinado e a maioria das paráfrases, mas pode errar frases novas; por isso o reforço. O humor aprendido acerta cerca de
  70–85 % das situações de teste e melhora com o uso. Tudo é salvo em disco (`nubi/` na pasta de dados; no Drive se o painel usa o Drive). A criação inicial
  (treino das intenções e do humor) leva cerca de 30–40 s na primeira vez.

## Pesquisa de vídeos (parte que ficou no Archive Studio)

A habilidade de pesquisa (`nubi/search.py`: critérios, gostos e estratégias por reforço) continua aqui, mas a **chamada à API do YouTube** (`youtube/discover.py`) ficou no Archive Studio.
No Archive Studio a aba «Descobrir» segue funcionando, guardando as preferências num arquivo próprio.

## Voltar a ligar no Archive Studio

O Archive Studio guarda tudo no histórico do git. O último commit COM a Nubi integrada foi `0c47649` (branch `claude/optimistic-heisenberg-oivnmm`):

```bash
git show 0c47649:archive_studio/nubi/brain.py   # ver
git checkout 0c47649 -- archive_studio/nubi tools/nubi_pc archive_studio/server/static/nubi.js tests/test_nubi.py tests/test_nubi_pc.py
```
