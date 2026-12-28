# PaperHunter

PaperHunter scrive, in inglese, un survey scientifico sul tema che gli dai: cerca i paper, li scarica e li
legge, fino a qualche centinaio, poi scrive. Il risultato è in Markdown e in LaTeX, con la bibliografia e, per
ogni citazione, le frasi che la sostengono.

> **In short (EN).** This page is about version 4, a rewrite. The ICAART 2027 paper, *PaperHunter: An Agentic
> Architecture for Auditable Scientific Survey Generation*, describes the version before it, called 3.6 here:
> its code is at tag [`icaart-2027`](https://github.com/rick0101/llm_university_project/tree/icaart-2027), its
> data are on [Zenodo](https://doi.org/10.5281/zenodo.25195645), and the link to the paper is at the top of the
> [`v3.6` branch](https://github.com/rick0101/llm_university_project/tree/v3.6). The results in the paper come
> from that version, which also has the paper's survey, after the audit of its citations, in `output/final/`. No
> person has evaluated the surveys of version 4 with a protocol yet.
>
> Give PaperHunter a topic and it writes a survey paper, with the sentences that support each citation. It
> searches arXiv, OpenAlex and, with a key, Semantic Scholar, selects papers by title and abstract, and
> downloads the open PDFs. It reads them with GROBID, matches each one to a DBLP, Crossref or arXiv record,
> summarizes and groups them, and drafts an outline for you to edit. Then it writes the sections: code and two
> models of different families check the citations, and what stays unsupported is removed, sentence and all.
>
> You need Python 3.10+, Docker and an OpenRouter key ([installation](#installazione)). The commands are
> `paperhunter search`, `paperhunter prepare` and `paperhunter write`
> ([example](#un-survey-dallinizio-alla-fine)). In one trial, 300 PDFs took about seven hours and $9, without the
> larger model that by default drafts the introduction, the open challenges, the conclusion and the abstract
> (about $2 more). The survey is in English; the help, the messages and this page are in Italian. For problems,
> open an [issue](https://github.com/rick0101/llm_university_project/issues). The project started as a Bachelor's
> thesis in Computer Science at the University of Modena and Reggio Emilia.

| Versione | Dove si trova | Che cos'è |
|---|---|---|
| **4** | ramo `master`, tag `v4.0.0` | questa: riscritta, per qualsiasi tema |
| **3.6** | [ramo `v3.6`](https://github.com/rick0101/llm_university_project/tree/v3.6), [tag `icaart-2027`](https://github.com/rick0101/llm_university_project/tree/icaart-2027) | quella dell'articolo per ICAART 2027, col suo survey: dati e misure sono su [Zenodo](https://doi.org/10.5281/zenodo.25195645). Ha anche delle prove sui jailbreak, che nell'articolo non ci sono. Nei suoi file il numero di versione è rimasto indietro (2.0.0 in `pyproject.toml`): fa fede il tag |

Che cosa cambia fra le due è in [Dalla 3.6 alla 4](#dalla-36-alla-4). Per provare la 4 si parte
dall'[installazione](#installazione); la 3.6, che ha le sue istruzioni, si prende con
`git clone --branch v3.6 https://github.com/rick0101/llm_university_project.git`.

## Come funziona

```mermaid
%%{init: {"flowchart": {"rankSpacing": 24, "nodeSpacing": 24, "subGraphTitleMargin": {"top": 4, "bottom": 10}}}}%%
flowchart TB
    tema(["tema e confini"]) --> search["search<br/>cerca, sceglie, scarica"]
    search --> prepare
    subgraph prepare ["prepare"]
        direction LR
        ingest["ingest<br/>frasi<br/>numerate"] --> resolve["resolve<br/>identità<br/>verificata"]
        resolve --> index["index<br/>vettori<br/>e parole"]
        index --> cards["cards<br/>una scheda<br/>per paper"]
        cards --> map["map<br/>gruppi<br/>di paper"]
        map --> outline["outline<br/>sezioni,<br/>coi paper"]
    end
    prepare --> persona(["una persona rivede l'outline"])
    persona --> write["write<br/>scrive, rilegge, verifica"]
    write --> export["export<br/>LaTeX e PDF"]
    classDef codice fill:#dbeafe,stroke:#1d4ed8,color:#111827
    classDef modello fill:#fef3c7,stroke:#b45309,color:#111827
    classDef umano fill:#dcfce7,stroke:#15803d,color:#111827
    class ingest,resolve,index,map,export codice
    class search,cards,outline,write modello
    class tema,persona umano
    style prepare fill:none,stroke:#9ca3af
```

In giallo i passi in cui decide un modello, e il codice ne controlla le risposte; in blu quelli in cui
decidono regole e calcoli; in verde ciò che tocca a una persona.

| Comando | Che cosa fa | Si paga | Codice |
|---|---|---|---|
| `search` | dal tema propone che cosa cercare, lo cerca su arXiv, OpenAlex e, con la sua chiave, Semantic Scholar, sceglie i paper da titolo e abstract e scarica i PDF liberi | poco | `search/` |
| `ingest` | dai PDF al testo con GROBID: sezioni, frasi numerate, bibliografia, e quali opere cita ogni frase | no | `ingestion/` |
| `resolve` | dà un'identità verificata ai documenti e alle opere che citano | no | `resolve/` |
| `index` | l'indice dei passaggi, brani di poche centinaia di parole: si cercano per significato (vettori) e per parole (BM25) | sì | `indexing/` |
| `cards` | una scheda per paper: contributi, risultati e limiti, con le frasi che li dicono | sì | `cards/` |
| `map` | raggruppa i paper simili, segnala quelli isolati e lascia fuori quelli fuori tema, che una persona può rimettere | poco | `structure/` |
| `outline` | propone sezioni e sottosezioni, coi paper di ognuna | poco | `structure/` |
| `write` | pianifica e scrive ogni sezione, la rilegge da sola e con le altre, ne verifica le citazioni e corregge, poi compone il survey | sì | `agents/` |
| `export` | rifà LaTeX e bibliografia di un survey finito, e il PDF | no | `postprocessing/` |

`prepare` lancia quelli da `ingest` a `outline`, uno dopo l'altro, e in mezzo scrive la bibliografia verificata
che `write` vuole (`corpus release`). Un comando interrotto, rilanciato, riprende da dove era arrivato (`write`
con `--resume`), e non ripaga ciò che aveva finito.

Due parole che tornano: il *corpus* è l'insieme dei PDF di un tema e di ciò che se ne ricava; un *run* è un
comando lanciato, con la sua cartella in `output/runs/`.

## Architettura

Tre regole valgono per tutto il programma. Ciò che si può controllare lo controlla il codice. Un modello
decide solo ciò che va capito, e il codice guarda la risposta prima di usarla. Ogni passo lascia su disco ciò
che ha fatto: una persona può guardarlo, correggerlo e rifare solo quello.

### Dal PDF alla citazione

1. **Frasi numerate.** GROBID legge il PDF, e il codice dà un numero a ogni frase. I passaggi dell'indice
   sono fatti di frasi intere.
2. **Quale opera è.** I PDF, e le opere che più paper citano, si cercano in DBLP, in Crossref e, se ne è
   scritto l'id, in arXiv. Solo un'identità certa dà una chiave BibTeX, che poi non cambia più. Titolo,
   autori e anno vengono da quelle fonti, non dal PDF.
3. **Chi parla.** Delle regole, non un modello, dicono se in una frase gli autori raccontano il lavoro
   loro, quello di altri, tutti e due, o se non si sa.
4. **Una scheda per paper.** Contributi, risultati e limiti rimandano alle frasi che li dicono. Il codice
   controlla che quelle frasi non parlino del lavoro di altri, e che i numeri ci siano davvero.
5. **La scrittura.** Il modello vede i paper come `P1`, `P2`, e cita frasi: `[P3.s17]`. Le chiavi non le
   scrive mai: ce le mette il codice, e così non può inventarne.
6. **La verifica.** Il codice guarda che la frase citata ci sia, che non parli del lavoro di altri e che
   contenga i numeri dell'affermazione (non quelli di una cifra sola, come in «3 modelli»). Poi leggono due
   modelli, i giudici.
7. **La provenienza.** Accanto al survey, `provenance.md` mette ogni frase con una citazione vicino alle
   parole che la sostengono.

Un'opera di cui non c'è il PDF si può nominare, se ne parlano almeno due paper di autori diversi: si cita con le
loro frasi, e solo per dire che cos'è, di chi e di quando.

### Come si scrive il survey

```mermaid
%%{init: {"flowchart": {"rankSpacing": 30, "nodeSpacing": 24, "subGraphTitleMargin": {"top": 4, "bottom": 10}}}}%%
flowchart TB
    subgraph scrive ["si scrive e si rilegge"]
        direction LR
        materiale["materiale<br/>schede,<br/>passaggi"] --> piano["piano<br/>tesi, e le<br/>loro frasi"]
        piano --> bozza["prima stesura<br/>un punto<br/>per volta"]
        bozza --> rilettura["due riletture<br/>di ogni<br/>sezione"]
        rilettura --> intero["una o due<br/>letture del<br/>survey intero"]
    end
    subgraph giudica ["si verifica ogni citazione"]
        direction LR
        controlli["controlli<br/>frasi, numeri,<br/>di chi è"] -- "sì" --> giudici{"due giudici:<br/>la fonte<br/>lo dice?"}
        giudici -- "no, fino a 3 volte" --> corregge["si corregge<br/>la frase"]
        corregge --> controlli
        controlli -- "no" --> corregge
        giudici -- "ancora no" --> toglie["si toglie<br/>tutta la frase"]
        giudici -- "sì" --> survey(["survey"])
        toglie --> survey
    end
    scrive --> giudica
    classDef codice fill:#dbeafe,stroke:#1d4ed8,color:#111827
    classDef modello fill:#fef3c7,stroke:#b45309,color:#111827
    class materiale,controlli,toglie,survey codice
    class piano,bozza,rilettura,intero,giudici,corregge modello
    style scrive fill:none,stroke:#9ca3af
    style giudica fill:none,stroke:#9ca3af
```

- **Per punti.** Una sottosezione con almeno quattro paper parte da un piano: da due a sette cose da
  sostenere, con le frasi che le provano o le limitano. Ogni capoverso si chiede a parte, e chi lo scrive
  vede solo le frasi del suo punto e il testo fin lì; la tabella si chiede una riga per paper. Le
  sottosezioni più piccole si scrivono in una volta.
- **Prima si rilegge, poi si giudica.** Ogni sezione si rilegge e si corregge due volte. Poi i giudici
  leggono il survey intero, e si tocca solo ciò che uno trova e un altro conferma; se qualcosa cambia lo
  rileggono, una volta sola.
- **Due giudici di famiglie diverse.** Il secondo legge solo ciò che il primo ha accettato: basta un no. Fra
  le citazioni vere se ne mette qualcuna sbagliata apposta, e quante ne sono passate lo dice il survey.
- **Ciò che non regge si toglie.** Dopo tre correzioni va via tutta la frase, mai solo la citazione. Chi
  corregge ricuce il capoverso, e i giudici rileggono ciò che è cambiato.
- **Per ultimo ciò che parla di tutto.** Prima il corpo, poi le sfide aperte e la conclusione, poi
  l'introduzione; l'abstract ha come sola fonte il survey. La metodologia la scrive il codice, coi numeri
  del corpus e le sue figure.

`write` è un grafo di LangGraph (scrivi, verifica, componi) e salva un checkpoint dopo ogni nodo.

### Quali modelli

Tutti passano da OpenRouter. Ogni ruolo ha il suo, che si cambia in `config.yaml`: vale
`openrouter.role_models`, se no `openrouter.chat_model`.

| Ruolo | Che cosa fa | Modello di partenza |
|---|---|---|
| `planner` | domande per le fonti, confronto dei paper diversi dagli altri, outline, piano delle sezioni, righe delle tabelle | DeepSeek V4.1 Flash |
| `relevance_filter` | sceglie i paper da titolo e abstract | DeepSeek V4.1 Flash |
| `cards` | scrive le schede | DeepSeek V4.1 Flash |
| `writer` | scrive il corpo | Claude Haiku 5.5 |
| `lead_writer` | prima stesura di introduzione, sfide aperte, conclusione e abstract | Claude Opus 5.6 |
| `reviser` | corregge | DeepSeek V4.1 Flash |
| `critic` | rilegge, ed è il primo giudice | DeepSeek V4.1 Flash |
| `judge` | è il secondo giudice | Mistral 5 Flash |
| embedding (`embedding.model`) | i vettori dei passaggi, delle schede e delle domande | Gemini Embedding 2 |

Ai modelli arriva il testo dei PDF. Ogni richiesta chiede a OpenRouter di usare solo fornitori che non
raccolgono i dati degli utenti (`data_collection: deny`).

#### Perché questi

Chi scrive e chi giudica sono stati scelti a dicembre 2026 dopo prove piccole, su poche sezioni di due survey.
Chi dava i voti leggeva alla cieca, ma era a sua volta un modello: i numeri spiegano le scelte, non fanno una
classifica. Per la scelta dei paper, le schede, l'outline, i piani, le correzioni e i vettori un confronto con
altri modelli manca.

- **DeepSeek V4.1 Flash fa quasi tutto perché di questi è il meno caro.** Un survey intero vuole più di mille
  richieste, e così lo si può far ragionare a lungo.
- **Claude Haiku 5.5 scrive il corpo perché si legge meglio.** Dallo stesso piano DeepSeek è un po' più fedele
  alle fonti (alla prima stesura regge il 68% delle citazioni, contro il 58%), ma la sua prosa è più pesante:
  9 contro 38 nell'indice di Flesch, dove 100 è facilissimo. Le citazioni imprecise poi di solito le fermano i
  giudici; la prosa pesante no. Alla cieca i modelli Claude hanno preferito sempre Haiku, gli altri si sono
  divisi quasi a metà.
- **Claude Opus 5.6 scrive solo le quattro parti generali**, che molti leggono per prime. Di cinque modelli
  messi a scrivere la stessa sottosezione in una volta ha preso i voti più alti (gli altri erano Sonnet 5.6, GPT
  6.2 Sol, GLM 5.4 e DeepSeek), ma di listino costa quaranta volte Haiku. Per il corpo non serve: Haiku,
  partendo da un piano, ha preso voti pari ai suoi.
- **Mistral 5 Flash è il secondo giudice perché costa poco e qui non scrive niente.** Un modello tende a
  [favorire i testi suoi](https://arxiv.org/abs/2404.13076), e il primo giudice, DeepSeek, è anche chi
  corregge. In due survey interi Mistral ha respinto 352 citazioni che DeepSeek aveva lasciato passare, più di
  metà di tutte quelle respinte. Haiku, provato come terzo giudice, costava più degli altri due insieme e
  trovava il 13% dei problemi.
- **Gemini Embedding 2 fa i vettori** perché chi lo produce [riporta](https://arxiv.org/abs/2605.27295)
  risultati fra i migliori nelle prove pubbliche. I vettori di 383 paper sono costati meno di un dollaro.

## Che cosa garantisce, e che cosa no

- **Nessuna opera citata senza identità.** Si cita solo un lavoro ritrovato in DBLP, Crossref o arXiv.
  Nel dubbio fra due lavori non se ne sceglie nessuno.
- **Nessuna citazione senza una prova.** Ogni citazione rimanda a frasi precise, e resta solo se i giudici
  dicono che la sostengono. Se no si corregge, o si toglie con tutta la frase.
- **A ciascuno il suo.** Delle regole riconoscono le frasi in cui un paper racconta il lavoro di altri, e
  per quelle il paper non si cita. Possono sbagliare (vedi [Limiti noti](#limiti-noti)).
- **Chi è diverso ha il suo posto.** Un paper con un metodo insolito, altre parole o un risultato contrario
  non si scarta per questo. Quelli sul tema che somigliano meno agli altri un modello li legge accanto ai più
  vicini, e annota che cosa portano di diverso, per chi propone l'outline, chi lo rivede e chi scrive.
- **Un articolo ritirato esce.** Se Crossref dice che il lavoro di un PDF è stato ritirato, quel PDF esce dal
  corpus; lo si può rimettere con `corpus add`.
- **Niente si perde in silenzio.** Se non risponde un servizio di cui non si può fare a meno, il comando si
  ferma e dice che cosa è successo; se durante una ricerca tace una fonte sola si va avanti con le altre, e lo
  si dice. Una sezione che non si riesce a finire lascia una bozza, con ciò che manca. Un paper rimasto fuori
  dal survey è elencato, col motivo se chi scrive l'ha dato.
- **La spesa di ogni comando ha un tetto**, controllato prima di ogni richiesta a pagamento, se non lo togli tu.

Non garantisce che il survey sia bello, completo o giusto nei giudizi, e non sostituisce il protocollo di
una rassegna sistematica. Anche i giudici sono modelli, e possono sbagliare. Le frasi senza citazione, come
un consiglio o il legame fra due temi, hanno solo le riletture e i controlli del codice. Il survey va letto
da una persona, che può dire la sua anche prima che si scriva (vedi
[Dove serve una persona](#dove-serve-una-persona)).

## Dalla 3.6 alla 4

| | 3.6, quella dell'articolo | 4 |
|---|---|---|
| Tema | la sicurezza dei modelli linguistici, scritta nei prompt | un'impostazione; un corpus per ogni tema |
| Ricerca dei paper | parole chiave date a mano; arXiv, Semantic Scholar, Hugging Face | le domande le propone un modello; arXiv, OpenAlex, Semantic Scholar |
| Identità di un'opera | un record di DBLP | un catalogo con DBLP, Crossref o arXiv |
| Lettura | tre livelli di riassunti, e un grafo facoltativo | una scheda per paper, legata a frasi numerate |
| Di chi è un risultato | non si controllava | ogni frase è degli autori, di altri, mista o incerta |
| Ricerca nel testo | vettori e parole, con un premio a sede e data | vettori e parole: conta solo il posto nelle due classifiche |
| Outline | il primo passo di `write` | un passo a parte, che una persona rivede |
| Scrittura | una richiesta per sezione | un piano, un capoverso per punto, una riga di tabella per paper |
| Verifica | un critico, lo stesso modello che scrive | riletture, lettura del survey intero, due giudici di famiglie diverse messi alla prova |
| Guasti e spesa | ripresa dai checkpoint | anche codici d'uscita, tetto di spesa, e niente ripresa se qualcosa è cambiato |
| Modelli | l'API di DeepSeek, embedding in locale | solo OpenRouter, embedding compresi |

Comandi nuovi: `prepare`, `resolve`, `cards`, `map`, `outline`, `corpus` e `usage`. Non ci sono più i
riassunti a livelli, il grafo (Neo4j), le figure generate da un modello (nella 3.6 già spente), il Writer ad
agenti, le lezioni e le regole che si aggiungevano ai prompt, il ponte verso AutoResearchClaw e le prove sui
jailbreak: restano nella 3.6.

La 4 ha anche due svantaggi: ora si pagano anche gli embedding, e nessuna persona ne ha ancora misurato i survey
con un protocollo. I numeri dell'articolo sono della 3.6.

## Installazione

Servono macOS o Linux (su Windows, WSL), Python 3.10 o più recente e Docker, per GROBID.

```bash
git clone https://github.com/rick0101/llm_university_project.git
cd llm_university_project
python3 -m venv venv
source venv/bin/activate
pip install -e .
```

I comandi si lanciano da questa cartella: qui il programma legge `config.yaml` e `prompts/`, e qui scrive i
suoi dati. Per questo serve la `-e`.

**Chiavi.** Copia `.env.example` in `.env` e scrivi la chiave di [OpenRouter](https://openrouter.ai),
l'unico fornitore di modelli, che si paga a consumo. Le altre voci sono facoltative. Quella di OpenAlex,
gratuita, conviene: con la chiave OpenAlex risponde a più domande al giorno, e dà PDF che altrove non si
prendono. Semantic Scholar si usa solo se c'è la sua.

**GROBID** serve solo a `ingest`, il primo passo di `prepare`, e va lasciato acceso in un altro terminale:

```bash
docker run --rm -p 8070:8070 lfoppiano/grobid:0.8.2-full
```

**L'indice di DBLP** serve solo ai temi di informatica: con lui `resolve` ne riconosce i lavori. Se non c'è, un
corpus nuovo ne fa a meno da sé, e gli bastano Crossref e arXiv; il tema di `config.yaml` invece lo vuole, e
senza `prepare` non parte. Si scaricano a mano `dblp.xml.gz` (oltre 1 GB) e `dblp.dtd` da
<https://dblp.org/xml/>, poi si crea l'indice, che occupa circa 3 GB (e uno o due in più mentre si crea):

```bash
python -m paperhunter.resolve.sources.dblp_dump dblp.xml.gz dblp.dtd
```

Per farne a meno anche col tema di `config.yaml`, o se l'indice c'è e il tema è di un altro campo, si scrive in
`config.yaml`, o nel `corpus.yaml` di quel tema:

```yaml
resolve:
  dblp_index: ""
```

Un corpus fatto senza l'indice ha già queste righe: se poi l'indice lo crei, toglile. Se `prepare` era già
passato, lancia `resolve --refresh` e poi di nuovo `prepare`, che da solo non riguarda i lavori già riconosciuti.

## Un survey dall'inizio alla fine

```bash
paperhunter search               # trova i paper, e chiede dove salvarli
paperhunter prepare              # dai PDF all'outline
paperhunter write --dry-run      # quanto costerà, senza spendere
paperhunter write
paperhunter export --pdf         # il PDF, se c'è tectonic o latexmk
```

Se `search` fa un corpus nuovo, ai comandi dopo serve il suo nome, `paperhunter --corpus NOME prepare`, e le
cartelle `output/` e `data/` di cui parla questa pagina stanno in `corpora/NOME/`. Per non ripeterlo:
`export PAPERHUNTER_CORPUS=NOME`.

1. **`search`** chiede per quale survey sono i paper, anche uno nuovo (il tema si scrive in inglese), e in
   quale cartella metterli. Un modello propone le domande per le fonti, che puoi cambiare, e poi sceglie da
   titolo e abstract: tiene i paper sul tema, e quelli vicini, che gli possono servire. Prima di scaricare
   dice quanti sono e quanto costerà leggerli, e puoi prendere solo quelli sul tema, o quanti ne vuoi
   (`--pdfs 300`). I PDF che non riesce ad avere [si aggiungono a mano](#i-pdf-che-mancano).
2. **`prepare`** porta i PDF fino alla bibliografia verificata e all'outline. Fa solo ciò che manca: si
   rilancia dopo un'interruzione, o dopo un'altra ricerca. Se i paper sono cambiati e un outline c'è già, si
   ferma lì, perché può avere le tue correzioni: `outline --keep` lo tiene, `outline --force` ne fa un altro.
3. **L'outline si rivede**: `output/map/outline.md` è da leggere, `outline.json` da correggere. Accanto ai
   paper diversi dagli altri c'è scritto che cosa portano.
4. **`write`** scrive il survey. Ha un tetto di spesa, 20 €: se la stima lo supera lo dice, e `--budget-eur`
   lo cambia. Il corpo ha circa 14.000 parole (`structure.body_words`), più le tabelle; con meno di cento
   paper ne ha meno, circa 130 per paper, anche se alzi quel valore. Per un testo più corto lo si abbassa, e
   si uniscono delle sottosezioni in `outline.json`: quelle con quattro paper o più ne hanno almeno 450 l'una.

Per orientarsi: a dicembre 2026, con 300 PDF di medicina e i soli modelli piccoli, `prepare` ha preso un'ora e
40 minuti e 2,3 $ (di più, se GROBID gira su un computer lento), `write` circa 5 ore e 6,4 $, per 35 sezioni e
900 citazioni. Il modello più grande, che scrive le quattro parti generali, aggiunge circa 2 $; `search` è a
parte. Con meno paper tutto dura e costa meno: per una prima prova, `search --pdfs 30`.

Altri comandi utili:

```bash
paperhunter query "Which defenses work against indirect prompt injection?"
paperhunter stats                # che cosa c'è: catalogo, indice, schede, survey, run
paperhunter corpus verify        # cartella, catalogo e testi salvati tornano?
paperhunter corpus snowball      # le opere che il corpus cita di più e non ha
paperhunter usage RUN_ID         # token e spesa di un run, per ruolo
paperhunter export --template ieeetran --pdf
```

`paperhunter --help` elenca tutti i comandi, e `paperhunter write --help` le opzioni di uno.

## Un survey per ogni tema

`config.yaml` ha un tema suo, la sicurezza dei modelli linguistici (`survey.topic`, in inglese), coi suoi
confini: che cosa sta dentro e che cosa fuori (`survey.scope`). Per un altro tema `search` fa un corpus nuovo,
in una cartella di `corpora/`. Tema, confini e titolo stanno nel suo `corpus.yaml`, che per lui può cambiare
ogni altra voce di `config.yaml`. I comandi ci lavorano con `--corpus`; senza, lavorano su quello di
`config.yaml`.

```bash
paperhunter search --corpus celle --topic "the degradation of perovskite solar cells"
paperhunter --corpus celle prepare      # e così gli altri comandi
paperhunter corpus new sale --topic "the desalination of sea water"   # vuoto, per chi ha già i PDF
paperhunter corpus list                 # i corpus che ci sono
```

Una ricerca nuova va in una cartella nuova del corpus, o in una che c'è. In uno script, `-y` toglie ogni
domanda: `-k` dice che cosa cercare, invece del modello, e `--folder` dove salvare.

```bash
paperhunter search --corpus celle -y -k '"moisture ingress" OR humidity' --folder umidita
```

Ogni ricerca resta su disco, con il motivo per cui ogni paper è stato tenuto o no. Una interrotta, rilanciata
uguale, riprende da dove era arrivata. Con `--pdfs` i paper in più restano di riserva: lo stesso comando con un
numero più grande scarica anche loro.

## I PDF che mancano

Un PDF si cerca su arXiv, nell'archivio di PubMed Central, agli indirizzi che danno le fonti, all'Internet
Archive e, con la sua chiave, da OpenAlex. Si tiene se ha del testo, e se nelle prime pagine c'è il DOI di
quel paper o il suo titolo, almeno in gran parte. Molti editori ai programmi non rispondono, e il programma
non cerca di aggirarli: quei PDF li può prendere una persona.

1. Alla fine `search` scrive una pagina coi link di quelli che mancano, `da_scaricare.html`, prima i più
   vicini al tema, e dice dov'è. Si apre col browser.
2. Scarica quelli che riesci ad avere, col nome che hanno, e poi:

```bash
paperhunter corpus import ~/Downloads        # una cartella, o dei file
```

Il comando riconosce dalle prime pagine quale paper è ogni PDF, lo copia al suo posto e dice quanti ne mancano
ancora. Si può ridare la stessa cartella: chi c'è già non si riprende. Gli altri PDF li lascia stare; con `--all`
entrano nel corpus anche loro, sottocartelle comprese, ed è il modo di aggiungere quelli che hai già. Poi, come
sempre, `prepare`.

## Dove serve una persona

1. **Che cosa è in tema.** `prepare` lascia in `output/map/scope_review.csv` i paper isolati o fuori tema:
   un «sì» o un «no» nella colonna `decision` vale più del giudizio del modello. Poi `map` e
   `outline --force`; se l'outline l'hai già corretto, togli da `outline.json` i paper esclusi e usa
   `outline --keep`.
2. **La struttura.** Dopo aver corretto `output/map/outline.json`, `outline` aggiorna `outline.md`, la versione
   da leggere, e dice quali paper sono rimasti senza un posto. Se nel frattempo la mappa è cambiata,
   `outline --keep` lo tiene ed elenca i paper nuovi in fondo a `outline.md`: l'identificatore accanto al
   titolo (`arxiv:…`, `doi:…`) va in `papers` di una sottosezione. `outline --force` ne propone uno nuovo e
   mette da parte il vecchio. Le rassegne sul tema senza risultati propri stanno in una sezione loro: se una
   serve al corpo, si scrive in una sottosezione.
3. **Le opere da aggiungere.** `corpus snowball` scrive in `output/proposals/` le opere che il corpus cita
   di più e non ha, se sono in tema (la seconda volta vuole `--out`, per non coprire le tue decisioni).
   Dopo aver riempito la colonna `decision`, `corpus decide output/proposals/snowball.csv` la registra e
   `corpus fetch` scarica da arXiv i PDF approvati. Poi di nuovo `prepare`: si paga solo ciò che è nuovo.

Anche il survey finito si può correggere, in `survey.md`: `export` ne rifà `survey.tex` e la bibliografia, e
dice quali citazioni si trovano in frasi cambiate dopo la verifica. Gli autori si danno con `--author`. Un
`survey.tex` ritoccato a mano si compila da sé (`tectonic survey.tex`), perché `export` lo rifarebbe.

Se invece vuoi una struttura diversa (una sottosezione in più, un paper spostato, o dei PDF nuovi, dopo
`prepare` e `outline --keep`), si corregge `outline.json` e si riscrive solo ciò che cambia. `RUN_ID` è la
cartella di quel survey in `output/runs/`; `paperhunter checkpoint list` elenca i run che si possono riusare
o riprendere.

```bash
paperhunter write --reuse RUN_ID --dry-run   # che cosa resta, che cosa si riscrive, quanto costa
paperhunter write --reuse RUN_ID
```

Le sottosezioni di quel run che l'outline chiede ancora uguali (stessi `papers`, `also`, `description` e
`topics`) restano com'erano, coi loro giudizi, e non si ripagano; possono aver cambiato titolo e posto. Le parti che parlano di tutto il survey si riscrivono sempre: per provarle con un altro modello basta
cambiare `lead_writer`, mentre gli altri modelli devono restare quelli. Le correzioni fatte a mano in
`survey.md` non passano al survey nuovo.

## Che cosa esce

I comandi della [tabella](#come-funziona) lasciano in `output/runs/<run_id>/` un `manifest.json`
(configurazione, modelli, spesa, esito) e, se hanno chiamato un modello, `calls.jsonl` (le chiamate, senza i
testi). Un `write` finito aggiunge la cartella `survey`:

| File | Che cosa c'è |
|---|---|
| `survey.md`, `survey.tex`, `references_final.bib` | il survey e la sua bibliografia |
| `figures/` | le figure della metodologia, al più tre, fatte coi numeri del corpus |
| `survey.pdf` | il PDF, dopo `export --pdf`: ci vuole [tectonic](https://tectonic-typesetting.github.io) o `latexmk` |
| `provenance.md`, `provenance.json` | ogni citazione con la sua frase e le parole che la sostengono |
| `citation_integrity_report.json` | il controllo finale su chiavi, voci e record verificati |
| `draft.md` | al posto degli altri, se qualche sezione non è finita: dice che cosa manca |

Accanto a lei, `paper_coverage.json` dice per ogni paper dell'outline dove è citato, o che non lo è.

## Il risultato migliore, o la spesa minore

`config.yaml` parte dalla qualità: chi fa le schede, chi corregge e chi giudica ragionano al massimo
(`reasoning_effort: "max"`), con spazio per arrivare in fondo (`max_output_tokens`). Una risposta può volere
diversi minuti. Quasi tutto è affidato a modelli piccoli; uno più grande scrive solo introduzione, sfide
aperte, conclusione e abstract (`role_models.lead_writer`). Se rifiuta il tema, come può fare con gli
attacchi ai modelli, o se si toglie quella riga, le scrivono gli altri. Per non farsi fermare nemmeno dalla
spesa:

```bash
paperhunter write --budget-eur none
```

Senza tetto il comando avvisa a ogni euro speso, e resta un limite solo: il credito della chiave di
OpenRouter. Se una risposta è venuta con meno ragionamento, perché il modello aveva finito i token,
la riga di fine comando lo dice. Per spendere meno: `reasoning_effort: "high"`,
`max_output_tokens: 32768`, `cards.thinking: false`, o un giudice di meno. Si sceglie prima di `write`.

## Spesa, interruzioni, errori

Il tetto di spesa di ogni comando sta in `config.yaml` (`budget`; un dollaro conta come un euro), e
`--budget-eur` lo cambia per una volta. `prepare` non ha quell'opzione: ogni suo passo ha il suo tetto, e se uno
lo raggiunge si rilancia `prepare`, o si alza quel tetto in `config.yaml`. Le stime si basano sui prezzi
pubblicati da OpenRouter. Quando il tetto è raggiunto, il comando si ferma prima di spendere altro.

Un `write` interrotto o incompleto si riprende, senza ripagare le sezioni già verificate:

```bash
paperhunter write --resume RUN_ID --budget-eur 30
```

Fino a quando non è finito non si toccano `config.yaml` (né il `corpus.yaml` del corpus), `prompts/` e
l'indice, se no la ripresa è rifiutata: per questo il tetto si alza con `--budget-eur`, che comprende la spesa
già fatta.

| Codice d'uscita | Significato |
|---|---|
| 0 | riuscito |
| 1 | non riuscito, non finito, o rifiutato prima di partire (come una ripresa dopo aver cambiato `config.yaml`) |
| 2 | opzioni o configurazione sbagliate |
| 3 | manca un servizio o un indice: il messaggio dice quale, e per un indice il comando che lo fa |
| 4 | dati non validi, come una citazione senza record verificato, o un catalogo che ancora non c'è |
| 5 | tetto di spesa raggiunto |
| 130 | interrotto con Ctrl-C, o con `kill` se gira in sottofondo |

Che cosa non va cancellato (per un corpus nuovo, dentro `corpora/NOME/`):

- `data/vectors.sqlite`, `data/cards/` e `output/runs/`, perché rifarli costa;
- `data/catalog.sqlite`, `output/map/` e `output/proposals/`, perché contengono le tue decisioni: da dove
  viene ogni paper, che cosa resta fuori, l'outline corretto.

## Il codice

| Cartella | Che cosa contiene |
|---|---|
| `paperhunter/` | il programma: i passi stanno nelle cartelle della [tabella dei comandi](#come-funziona) |
| `paperhunter/catalog/` | il catalogo in SQLite: lavori, documenti, chiavi, versioni, decisioni |
| `paperhunter/attribution/` | di chi parla ogni frase |
| `paperhunter/llm/` | i modelli per ruolo, le richieste a OpenRouter, il tetto di spesa |
| `paperhunter/contracts/` | i documenti che un passo lascia all'altro, coi loro schemi JSON |
| `paperhunter/runs/` | i run: manifest, checkpoint, ripresa |
| `prompts/` | i testi dati ai modelli, gli stessi per ogni tema |
| `config.yaml` | tutte le impostazioni, commentate |
| `tests/` | la suite, senza rete né modelli veri |

```bash
pip install -e ".[dev]"
python -m pytest -q
```

I PDF, che sono di altri, e tutto ciò che la pipeline ne ricava (`scaricati/`, `corpora/`, `data/`,
`output/`, `cache/`) non sono in questa repo.

## Limiti noti

- Il survey è in inglese, e così i paper che sa leggere bene.
- Dei PDF si leggono il testo e le didascalie: non le tabelle, le formule, le immagini e le note a piè di
  pagina. Una scansione senza testo resta fuori, e `ingest` lo dice.
- `search` trova ciò che ha un PDF libero, e sceglie da titolo e abstract. Un paper che si legge solo con un
  abbonamento [si aggiunge a mano](#i-pdf-che-mancano), e così un PDF libero che non arriva: succede
  soprattutto in medicina.
- `resolve` conosce ciò che è in DBLP e Crossref, e i preprint di arXiv di cui è scritto l'id. Un
  rapporto tecnico o un sito non hanno un'identità, e non si citano.
- Una citazione resta se la accettano due modelli, o quello che risponde, e possono sbagliare entrambi.
  Le prove in `provenance.md` servono a controllarli.
- Chi parla in una frase lo dicono regole pensate per l'inglese scientifico: quando non sono sicure lo
  dicono, ma possono sbagliare anche loro.
- Quasi ogni frase cita una fonte sola: i confronti stanno soprattutto nelle tabelle e in chiusura di
  sezione. Il testo resta denso, e per chiarezza le rassegne scritte da persone vanno meglio.
- Finora il programma ha scritto survey su due temi: la sicurezza dei modelli linguistici e l'esercizio
  fisico per il mal di schiena. Di un campo nuovo conviene leggere con attenzione le prime sezioni.
- Con circa 400 paper `write` ha usato fino a 4,4 GB di memoria. Da `resolve` a `write` il programma
  lavora meno di mezz'ora; il resto del tempo aspetta Crossref e i modelli.
- La prima volta `resolve` aspetta Crossref per le opere di cui una bibliografia non dà il DOI: con 300
  paper di medicina poche centinaia di domande, di 6 secondi l'una, cioè circa mezz'ora. Con un tuo
  indirizzo e-mail in `CROSSREF_MAILTO`, nel `.env`, ne ammette di più. Si può interrompere: ciò che è
  fatto resta.

## Domande e problemi

Nelle [issue di GitHub](https://github.com/rick0101/llm_university_project/issues), col comando lanciato e il
messaggio che ha dato.

## Licenza

MIT, vedi [LICENSE](LICENSE).
