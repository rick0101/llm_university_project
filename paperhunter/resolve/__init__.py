"""Il resolver bibliografico: da un PDF o da una voce di bibliografia al lavoro che è.

- ``records`` — ``Record``, il lavoro come lo descrive una fonte, e ``SourceError``
- ``sources`` — le fonti: DBLP (dal dump, in locale), Crossref, arXiv
- ``versions`` — quando due record sono lo stesso lavoro, e quale versione si cita
- ``rules`` — quando un record è l'opera cercata
- ``resolver`` — la ricerca; ``identity`` — l'esito nel catalogo; ``run`` — il comando
"""
