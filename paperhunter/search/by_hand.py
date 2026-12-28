"""I PDF che si prendono a mano: quali mancano, e di quale paper è uno che è arrivato.

A una persona un sito dà spesso ciò che a un programma nega, e un abbonato ha il resto. Chi scarica
col suo browser ha la pagina coi link (``write_page``); il file che ne esce si chiama come vuole il
sito, e quale paper è lo dicono le sue prime pagine (``which``). A metterlo al suo posto pensa
``command.take_in``.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from html import escape
from pathlib import Path
from typing import NamedTuple, Optional

from paperhunter import config, corpora
from paperhunter.catalog.keys import bare, family
from paperhunter.resolve import opening
from paperhunter.search.checkpoint import Found, Search, names_of, saved
from paperhunter.search.download import Downloader
from paperhunter.utils.files import write_atomic

PAGE = "da_scaricare.html"
# Che cosa dice, prima del titolo, un file che sta accanto a un articolo; solo lettere.
_BESIDE = re.compile(r"supplementa(?:ry|l)(?:information|materials?|appendi|files?|data|online)|"
                     r"supplementto|supportinginformation|peerreviewfile|reportingsummary")

_HEAD = """\
<!doctype html>
<html lang="it">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PDF da scaricare a mano</title>
<style>
:root {{ color-scheme: light dark }}
body {{ font: 16px/1.5 system-ui, sans-serif; max-width: 46rem; margin: 2rem auto;
       padding: 0 1rem }}
li {{ margin: 0.8rem 0 }}
small {{ opacity: 0.75 }}
</style>
</head>
<body>
<h1>PDF da scaricare a mano: {many}</h1>
<p>Sono di paper scelti per il survey su «{topic}», che il programma non ha potuto prendere.</p>
<ol>
<li>Apri i link e scarica i PDF che riesci ad avere, dove vuoi e col nome che hanno.</li>
<li>Poi, con la cartella in cui sono finiti: <code>{command}</code></li>
</ol>
"""


class Missing(NamedTuple):
    """Un paper senza PDF, e la ricerca che l'ha scelto."""

    search: Search
    paper: Found


def arrived() -> list[tuple[str, Found]]:
    """I PDF che le ricerche del corpus hanno preso e che ci sono ancora, coi loro paper."""
    return [(paper.download_path, paper) for search in saved()
            for paper in search.having("downloaded")
            if paper.download_path and Path(paper.download_path).is_file()]


def missing(everything: bool = False) -> list[Missing]:
    """I paper scelti dalle ricerche del corpus e rimasti senza PDF, prima quelli sul tema;
    ``everything``: anche quelli che non si è provato a scaricare."""
    there, found = arrived(), []
    files = Downloader(Path(config.settings.download.download_dir), whose=there)
    seen = {name for _, paper in there for name in names_of(paper)}
    for search in sorted(saved(), key=lambda search: search.created_at):
        for paper in search.having("download_failed", "relevant", "reserve"):
            if (everything or paper.download_error) and seen.isdisjoint(names_of(paper)) and (
                    not files.has(paper)):
                seen.update(names_of(paper))
                found.append(Missing(search, paper))
    return sorted(found, key=lambda one: one.paper.relevance != "core")


def write_page() -> Optional[Path]:
    """La pagina coi link dei PDF che mancano; None se non ne manca nessuno, e allora quella di
    prima si toglie."""
    path = Path(config.settings.search.checkpoint_dir) / PAGE
    papers = [one.paper for one in missing()]
    if not papers:
        path.unlink(missing_ok=True)
        return None
    text = _HEAD.format(many=len(papers), topic=escape(config.settings.topic),
                        command=escape(corpora.command("corpus import ~/Downloads")))
    for said, some in (("Sul tema", [one for one in papers if one.relevance == "core"]),
                       ("Vicini al tema", [one for one in papers if one.relevance != "core"])):
        if some:
            text += f"<h2>{said} ({len(some)})</h2>\n<ol>\n{''.join(map(_item, some))}</ol>\n"
    write_atomic(path, f"{text}</body>\n</html>\n".encode())
    return path


def _item(paper: Found) -> str:
    who = ", ".join(paper.authors[:3]) + (" e altri" if len(paper.authors) > 3 else "")
    about = [who, str(paper.published_date.year) if paper.published_date else "",
             *(_link(url, "PDF") for url in paper.pdf_urls[:1])]
    return (f"<li>{_link(paper.url, paper.title)}<br>\n<small>{', '.join(filter(None, about))}. "
            f"{escape(paper.download_error or '')}</small></li>\n")


def _link(url: str, text: str) -> str:
    return f'<a href="{escape(url)}">{escape(text)}</a>' if (
        url.startswith(("https://", "http://"))) else escape(text)


def which(text: str, wanted: Sequence[Missing]) -> Optional[Missing]:
    """Di quale di questi paper sono le prime pagine di un PDF; None se non è chiaro. Vale il primo
    DOI che stampa, o il titolo in cima (``resolve.opening``); un titolo corto, o di due paper,
    vuole anche il primo autore.

    Misurato su 300 PDF veri, tutti di un tema: 295 al loro posto, 4 di nessuno. Senza il loro paper
    fra quelli da scegliere 6 vanno a un altro, che per 5 è lo stesso lavoro in un'altra versione.
    """
    first = opening.from_first_doi(text)
    for one in wanted:
        if first and one.paper.doi and opening.begins_with(first, one.paper.doi):
            return one
    titles: defaultdict[str, list[Missing]] = defaultdict(list)
    for one in wanted:
        titles[bare(one.paper.title)].append(one)
    there = bare(text)
    for title in opening.on_top(text, titles):
        some = [one for one in titles[title] if any(
            family(name) in there for name in one.paper.authors[:1])]
        if not some and len(titles[title]) == 1 and len(title) >= opening.LONG:
            some = titles[title]
        if some:
            return some[0] if len(some) == 1 else None
    return None


def is_beside(text: str, title: str) -> bool:
    """Se queste prime pagine non sono dell'articolo, ma di un suo allegato."""
    there = bare(text)
    place = there.find(bare(title))
    return bool(_BESIDE.search(there[:place if place >= 0 else 300]))
