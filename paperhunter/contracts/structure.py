"""
Contratti della struttura del survey.

- ``CorpusMap`` = ``corpus_map/1``: i gruppi di paper simili, chi resta isolato e chi resta fuori,
  da cui si fa l'outline (``paperhunter.structure.corpus_map``).
- ``Differences`` = ``differences/1``: che cosa hanno di diverso i paper che somigliano meno agli
  altri (``paperhunter.structure.differences``).
- ``Outline`` = ``outline/1``: il corpo del survey, sezioni e sottosezioni coi paper di cui parla
  ognuna (``paperhunter.structure.outline``). Si può correggere a mano.

Parti: ``CorpusGroup``, ``MappedWork``, ``Difference``, ``OutlineSection``, ``OutlineUnit``.
"""

from __future__ import annotations

from collections import Counter
from typing import ClassVar, Literal, Optional

from pydantic import Field, model_validator

from paperhunter.contracts._base import Contract, Part, Sha256Hex, WorkId

__all__ = [
    "CorpusGroup", "CorpusMap", "Difference", "Differences", "MappedWork", "Outline",
    "OutlineSection", "OutlineUnit"
]


class CorpusGroup(Part):
    """Paper che parlano di cose vicine."""

    works: list[WorkId] = Field(..., min_length=1, description="Dal più vicino al centro")
    terms: list[str] = Field(..., description="Le parole che lo distinguono dagli altri")


class MappedWork(Part):
    """Un paper nella mappa."""

    group: str = Field(..., description="Il suo gruppo")
    next_group: Optional[str] = Field(None, description="Il più vicino degli altri")
    centrality: float = Field(..., ge=-1, le=1, description="Coseno col centro del gruppo")
    isolated: bool = Field(..., description="È tra i meno simili ai suoi vicini")
    role: Literal["foundational", "benchmark", "outlier", "central", "member"] = Field(
        ..., description="Il primo che vale, in quest'ordine"
    )
    cited_by: int = Field(..., ge=0, description="Lavori del corpus che lo citano")


class CorpusMap(Contract):
    """Mappa del corpus, ``corpus_map/1``. A parità d'ingresso è sempre la stessa."""

    SCHEMA: ClassVar[str] = "corpus_map/1"
    schema_version: Literal["corpus_map/1"] = Field("corpus_map/1", alias="schema")

    input_sha: Sha256Hex = Field(..., description="Testi, modello dei vettori, regole, decisioni")
    groups: dict[str, CorpusGroup] = Field(..., description="Dal più grande")
    works: dict[WorkId, MappedWork] = Field(..., description="I paper da coprire nel survey")
    left_out: dict[WorkId, Literal[
        "not_ingested", "not_citable", "related_survey", "no_card", "off_scope"
    ]] = Field(..., description="I lavori del corpus che non ci sono: il primo motivo che vale")
    stability: Optional[float] = Field(
        None, description="Quanto i gruppi restano gli stessi togliendo un paper su dieci (ARI)"
    )

    @model_validator(mode="after")
    def _every_work_in_its_group(self) -> CorpusMap:
        grouped = {work_id: name for name, group in self.groups.items() for work_id in group.works}
        if sum(len(group.works) for group in self.groups.values()) != len(grouped) or (
                grouped != {work_id: work.group for work_id, work in self.works.items()}):
            raise ValueError("gruppi e opere non dicono la stessa cosa")
        if self.works.keys() & self.left_out.keys():
            raise ValueError("un'opera è sia nella mappa sia fuori")
        return self


class Difference(Part):
    """Un paper letto accanto a quelli che gli somigliano di più."""

    read_sha: Sha256Hex = Field(..., description="Di ciò che il modello ha letto")
    brings: str = Field(..., description="Che cosa fa o trova solo lui; vuoto: niente")
    changes: str = Field(..., description="Che cosa ne segue per gli altri")
    compare: list[WorkId] = Field(..., description="Con chi confrontarlo, dal più utile")


class Differences(Contract):
    """I paper che somigliano meno agli altri, ``differences/1``."""

    SCHEMA: ClassVar[str] = "differences/1"
    schema_version: Literal["differences/1"] = Field("differences/1", alias="schema")

    papers: dict[WorkId, Difference] = Field(..., description="Quelli letti finora")


class OutlineUnit(Part):
    """Una sottosezione: ciò che il Writer scrive in una volta."""

    title: str = Field(..., min_length=1)
    description: str = Field("", description="Che cosa deve dire")
    topics: list[str] = Field(default_factory=list, description="Gli argomenti, in ordine")
    papers: list[WorkId] = Field(..., min_length=1, description="I paper di cui parla")
    also: list[WorkId] = Field(
        default_factory=list, description="Paper di un'altra unità, da richiamare soltanto"
    )


class OutlineSection(Part):
    """Una sezione del corpo: un titolo sopra le sue unità."""

    title: str = Field(..., min_length=1)
    description: str = Field("", description="Che cosa tiene insieme le sue unità")
    units: list[OutlineUnit] = Field(..., min_length=1)


class Outline(Contract):
    """Il corpo del survey, ``outline/1``. Introduzione, sfide aperte e conclusione non ci sono:
    le aggiunge il codice."""

    SCHEMA: ClassVar[str] = "outline/1"
    schema_version: Literal["outline/1"] = Field("outline/1", alias="schema")

    map_sha: Sha256Hex = Field(..., description="``input_sha`` della mappa da cui viene")
    made_by: Literal["model", "code"] = Field(
        ..., description="``code``: le proposte del modello non andavano"
    )
    sections: list[OutlineSection] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _every_paper_has_one_place(self) -> Outline:
        units = [unit for section in self.sections for unit in section.units]
        papers = [work_id for unit in units for work_id in unit.papers]
        if twice := sorted(work_id for work_id, n in Counter(papers).items() if n > 1):
            raise ValueError(f"in «papers» due volte: {', '.join(twice)}; la seconda va in «also»")
        for unit in units:
            if wrong := sorted(set(unit.also) - (set(papers) - set(unit.papers))):
                raise ValueError(f"«{unit.title}»: in «also» vanno paper di un'altra unità, non "
                                 f"{', '.join(wrong)}")
        return self
