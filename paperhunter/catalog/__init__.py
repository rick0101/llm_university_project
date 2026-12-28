"""Catalogo del corpus: lavori, documenti e chiavi in un file SQLite (``catalog.path``).

- ``Catalog`` (``store``): letture del Protocol ``CatalogService`` e scritture in transazione;
- ``make_key``, ``normalize_id`` (``keys``): chiave BibTeX stabile e forma normale degli
  identificatori;
- ``migrate`` (``migrate_v36``): primo catalogo dai file della v3.6 (``corpus migrate``);
- ``acquisition``: ricerche, aggiunte manuali e provenienza di ogni documento;
- ``release``: l'elenco pubblicabile del corpus e la sua bibliografia;
- ``bibtex``: forma canonica di una voce; ``bib_file``: leggere e scrivere un file ``.bib``.

Ogni guasto è un ``CatalogError`` (exit 4).
"""

from paperhunter.catalog.keys import make_key, normalize_id
from paperhunter.catalog.store import Catalog

__all__ = ["Catalog", "make_key", "normalize_id"]
