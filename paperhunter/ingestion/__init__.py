"""
Modulo Ingestion — Pipeline di processing incrementale dei PDF scientifici.

Componenti:
- ``grobid_client.GrobidClient`` — Client GROBID Docker (PDF → TEI-XML)
- ``tei_store`` — I TEI su disco, riusati dagli ingest dopo
- ``tei_parser.parse_tei`` — TEI → sezioni, frasi con ``sid``, richiami, bibliografia
- ``passages`` — I passaggi di un documento, le unità dell'indice
- ``ingestion_pipeline.IngestionPipeline`` — Orchestratore ingestion completo
"""

from paperhunter.ingestion.ingestion_pipeline import IngestionPipeline, IngestionReport

__all__ = ["IngestionPipeline", "IngestionReport"]
