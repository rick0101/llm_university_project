"""Listino dei prezzi di OpenRouter finto, per i test che passano dal client vero.

Come su OpenRouter: i modelli chat in ``GET /models``, quelli di embedding solo in
``GET /embeddings/models``, e per ogni modello ``GET /models/{id}/endpoints`` (i provider, con i
loro prezzi). ``install(monkeypatch, chat=..., embeddings=...)`` sostituisce
``cost_meter._http_get_json`` (l'unico accesso alla rete del misuratore) con un ``PriceWire`` e
svuota la cache del processo; ogni modello ha di default un endpoint ai prezzi del listino.
Il ``PriceWire`` conta le letture e oltre ``limit``, o per un URL senza risposta, solleva una
``BaseException`` (un ciclo che non si ferma, o una lettura inattesa, fallisce subito).

Nessun listino è installato di default (``conftest`` non ne installa): ogni file che passa dal
client vero dentro la CLI lo installa da sé. Importa solo la libreria standard e
``paperhunter.llm.cost_meter``.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Optional, Union

from paperhunter.llm import cost_meter

# Prezzi come quelli del listino di OpenRouter (USD per token), per i modelli dei test.
CHAT_PRICE = {"prompt": "0.0000003", "completion": "0.0000012", "request": "0"}
EMBED_PRICE = {"prompt": "0.00000015", "completion": "0", "request": "0"}

Pricing = Mapping[str, Any]


class PriceWireRunaway(BaseException):
    """Più letture del listino del previsto, o un URL inatteso: attraversa ogni ``except
    Exception``."""


def listing(prices: Mapping[str, Pricing],
            canonical: Optional[Mapping[str, str]] = None) -> dict[str, Any]:
    """Corpo di ``GET /models`` (o ``/embeddings/models``): una voce per modello
    (``canonical``: id → canonical_slug)."""
    canonical = canonical or {}
    return {"data": [
        {"id": model, "canonical_slug": canonical.get(model, model), "name": model,
         "pricing": dict(pricing)}
        for model, pricing in prices.items()
    ], "links": {"next": None}}


def endpoints(model: str, *pricings: Pricing) -> dict[str, Any]:
    """Corpo di ``GET /models/{model}/endpoints``: un endpoint (provider) per prezzo."""
    return {"data": {"id": model, "name": model, "endpoints": [
        {"name": f"Provider {i} | {model}", "model_id": model, "provider_name": f"Provider {i}",
         "tag": f"provider-{i}", "pricing": dict(pricing)}
        for i, pricing in enumerate(pricings)
    ]}}


def endpoints_path(model: str) -> str:
    return f"/models/{model}/endpoints"


Reply = Union[Mapping[str, Any], BaseException, Callable[[str], Any]]


class PriceWire:
    """``_http_get_json`` finto: risponde per percorso (``/models``, ``/embeddings/models``,
    ``/models/{id}/endpoints``).

    ``replies`` mappa il suffisso dell'URL a un corpo, a un'eccezione da sollevare o a una
    funzione dell'URL (il suffisso più lungo che combacia); un URL senza risposta solleva
    ``PriceWireRunaway`` (il test non l'aspettava).
    """

    def __init__(self, replies: Mapping[str, Reply], limit: int = 40) -> None:
        self.replies = dict(replies)
        self.limit = limit
        self.urls: list[str] = []

    def __call__(self, url: str, timeout: float) -> Any:
        self.urls.append(url)
        if len(self.urls) > self.limit:
            raise PriceWireRunaway(f"più di {self.limit} letture del listino")
        # Il suffisso più lungo vince: ``/embeddings/models`` finisce anche con ``/models``.
        for suffix, reply in sorted(self.replies.items(), key=lambda kv: -len(kv[0])):
            if url.endswith(suffix):
                if isinstance(reply, BaseException):
                    raise reply
                if callable(reply):
                    reply = reply(url)
                    if isinstance(reply, BaseException):
                        raise reply
                return copy.deepcopy(reply)
        raise PriceWireRunaway(f"listino finto: nessuna risposta per {url}")

    @property
    def count(self) -> int:
        return len(self.urls)

    def reads(self, suffix: str) -> int:
        """Letture di un percorso (per esempio ``/models`` o un ``endpoints_path``)."""
        return sum(1 for url in self.urls if url.endswith(suffix)
                   and not (suffix == "/models" and url.endswith("/embeddings/models")))


def wire_for(chat: Optional[Mapping[str, Pricing]] = None,
             embeddings: Optional[Mapping[str, Pricing]] = None, *,
             providers: Optional[Mapping[str, Sequence[Pricing]]] = None,
             limit: int = 40) -> PriceWire:
    """Il ``PriceWire`` di un listino: ``chat`` in ``/models``, ``embeddings`` in
    ``/embeddings/models``, gli endpoint di ogni modello (di default uno ai prezzi del listino;
    ``providers``: modello → prezzi dei suoi endpoint)."""
    chat, embeddings, providers = chat or {}, embeddings or {}, providers or {}
    replies: dict[str, Reply] = {"/models": listing(chat),
                                 "/embeddings/models": listing(embeddings)}
    for model, pricing in {**chat, **embeddings}.items():
        replies[endpoints_path(model)] = endpoints(model, *providers.get(model, [pricing]))
    return PriceWire(replies, limit=limit)


def install(monkeypatch, chat: Union[Mapping[str, Pricing], PriceWire, None] = None,
            embeddings: Optional[Mapping[str, Pricing]] = None, *,
            providers: Optional[Mapping[str, Sequence[Pricing]]] = None) -> PriceWire:
    """Listino finto per il test (e cache del processo vuota); restituisce il ``PriceWire``.

    ``chat``: modello → prezzi in ``/models`` (o un ``PriceWire`` già pronto); ``embeddings``:
    modello → prezzi in ``/embeddings/models``; ``providers`` come in ``wire_for``.
    """
    wire = chat if isinstance(chat, PriceWire) else wire_for(chat, embeddings,
                                                             providers=providers)
    monkeypatch.setattr(cost_meter, "_http_get_json", wire)
    monkeypatch.setattr(cost_meter, "_listings", {})
    return wire


def configured(settings, *extra_chat: str) -> tuple[dict[str, Pricing], dict[str, Pricing]]:
    """(chat, embeddings) dei modelli configurati in ``settings`` (più ``extra_chat``) ai prezzi
    finti: il misuratore li risolve tutti alla prima prenotazione."""
    chat = [settings.openrouter.chat_model, *settings.openrouter.role_models.values(),
            *extra_chat]
    return ({model: CHAT_PRICE for model in chat if model},
            {settings.embedding.model: EMBED_PRICE})
