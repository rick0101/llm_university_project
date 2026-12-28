"""Niente GraphRAG né Neo4j nella config e nella riga di comando."""

import pytest


def test_settings_have_no_graph_configuration():
    from paperhunter.config import settings

    assert not hasattr(settings, "neo4j")
    assert not hasattr(settings.retrieval, "graph_weight")


def test_index_cli_has_no_graph_flags():
    from paperhunter.main import build_parser

    parser = build_parser()
    assert parser.parse_args(["index"]).command == "index"
    for flag in ("--graph", "--communities", "--skip-neo4j", "--clear-graph"):
        with pytest.raises(SystemExit):
            parser.parse_args(["index", flag])
