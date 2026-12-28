"""TEI finti con la forma di quelli di GROBID 0.8.2."""

from __future__ import annotations

from typing import Optional

PARAMETERS = (
    "startPage=-1, endPage=-1, consolidateCitations=0, consolidateHeader=0, consolidateFunders=0, "
    "includeRawAffiliations=false, includeRawCitations=true, includeRawCopyrights=false, "
    "generateTeiIds=false, generateTeiCoordinates=[s, head, ref, biblStruct, figure], "
    "sentenceSegmentation=true, flavor=null")


def tei(body: str = "", *, title: str = "Un titolo", header: str = "", abstract: str = "",
        bibliography: str = "", annex: Optional[str] = "", version: str = "0.8.2",
        parameters: str = PARAMETERS) -> str:
    """Un TEI: ``body`` e ``annex`` (None se manca) sono dei ``<div>``, ``bibliography`` dei
    ``<biblStruct>``."""
    annexes = "" if annex is None else f'<div type="annex">{annex}</div>'
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<TEI xml:space="preserve" xmlns="http://www.tei-c.org/ns/1.0">
<teiHeader xml:lang="en"><fileDesc>
<titleStmt><title level="a" type="main">{title}</title></titleStmt>
{header}</fileDesc>
<encodingDesc><appInfo>
<application version="{version}" ident="GROBID" when="2026-12-22T11:48+0000">
<desc>GROBID</desc>
<label type="revision">a91ee48</label>
<label type="parameters">{parameters}</label>
</application>
</appInfo></encodingDesc>
<profileDesc><abstract>{abstract}</abstract></profileDesc>
</teiHeader>
<text xml:lang="en"><body>{body}</body>
<back>
{annexes}
<div type="references"><listBibl>{bibliography}</listBibl></div>
</back></text></TEI>"""


def div(*paragraphs: str, head: str = "", n: str = "") -> str:
    """Una sezione; ogni paragrafo è una stringa di ``<s>`` o testo senza frasi segnate."""
    number = f' n="{n}"' if n else ""
    title = f"<head{number}>{head}</head>" if head else ""
    return f"<div>{title}{''.join(f'<p>{p}</p>' for p in paragraphs)}</div>"


def s(text: str, page: int = 1) -> str:
    return f'<s coords="{page},10.0,20.0,30.0,8.0;{page + 1},1.0,2.0,3.0,8.0">{text}</s>'


def ref(marker: str, target: str = "") -> str:
    link = f' target="#{target}"' if target else ""
    return f'<ref type="bibr" coords="1,1.0,1.0,1.0,1.0"{link}>{marker}</ref>'


def entry(ref_id: str, surname: str, year: str, *, raw: str = "", inner: str = "",
          forename: str = "Ada") -> str:
    """Una voce della bibliografia; ``raw`` di default dice le stesse cose."""
    raw = raw or f"{forename} {surname}. Un lavoro di {surname}. {year}."
    return (f'<biblStruct xml:id="{ref_id}"><analytic><title level="a" type="main">Un lavoro di '
            f'{surname}</title><author><persName><forename type="first">{forename}</forename>'
            f'<surname>{surname}</surname></persName></author>{inner}</analytic><monogr><title '
            f'level="j">Una rivista</title><imprint><date type="published" when="{year}"/>'
            f'</imprint></monogr><note type="raw_reference">{raw}</note></biblStruct>')
