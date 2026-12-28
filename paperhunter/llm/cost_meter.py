"""Tetto di spesa del comando e prezzi dei modelli dal listino pubblico di OpenRouter.

Misuratore (``CostMeter``): uno per processo, lo apre la CLI (``configure``) per il comando in
corso. Tetto = ``--budget-eur`` se dato, altrimenti ``budget.commands[<comando>]``, altrimenti
``budget.default_eur``; 1 $ conta come 1 €. ``none`` è nessun tetto: niente ferma la spesa, e a
ogni euro speso lo si dice. Il tetto è del comando: la spesa iniziale conta solo
le righe di ``calls.jsonl`` del run con ``stage`` uguale a quello del comando (lo stage di
default del log, cioè il nome del comando), così ``write --resume`` riparte dalla spesa di write
e un run condiviso da più comandi (lo stesso ``--run-id`` per index, cards e write) non somma la
spesa degli altri. Senza log attivo vale 0.

La spesa iniziale si legge alla prima prenotazione (o alla prima lettura di ``spent``), non
all'apertura: un comando che non spende non legge né ``calls.jsonl`` né il listino e non avvisa.
Per riga: il costo registrato; senza costo ma con token, i token ai prezzi del misuratore (qui
sotto); senza costo e senza token (richiesta senza risposta: timeout, connessione caduta) 0,
anche se nel processo che l'ha fatta contava la stima: limite noto. Una riga che non è
``call/1``, o una somma che trabocca: ``DataError`` (exit 4) con percorso e riga.

Alla prima prenotazione, prima di prenotare, il misuratore risolve i prezzi di tutti i modelli
configurati (``openrouter.chat_model``, i valori di ``openrouter.role_models``,
``embedding.model``): un modello assente ferma il comando (exit 2) prima di ogni spesa.

Prima di ogni richiesta HTTP a pagamento (chat: principale, recupero, continuazioni, tentativi;
embedding: ogni lotto) il client (``paperhunter.llm.client``) prenota una stima (``reserve``):

- token d'ingresso: byte UTF-8 di tutto il testo inviato, più ``MARGIN_TOKENS`` per richiesta e
  ``MARGIN_TOKENS_PER_TEXT`` per testo (un token copre almeno un byte; il margine copre template
  e token speciali);
- token d'uscita: ``max_tokens`` della richiesta (0 per l'embedding);
- prezzi (``price_for``): per campo il più alto tra il prezzo del modello nel listino, ogni voce
  delle sue ``pricing.overrides`` (fasce per lunghezza del prompt, fasce orarie) e ogni endpoint
  (provider) del modello, con le sue ``overrides``. Ingresso: il più alto tra ``prompt`` e i
  prezzi ``input_cache*`` (lettura e scrittura in cache, anche ``_1h``); uscita: il più alto tra
  ``completion`` e ``internal_reasoning``; più ``request`` per richiesta; ``discount`` ignorato.
  Con ``openrouter.max_price_ratio`` contano solo i provider entro il prezzo massimo (``most``), che
  il client manda con la richiesta: agli altri non può finire.

La stima copre il costo vero se OpenRouter fattura ai prezzi pubblicati dai provider del modello
(con ``data_collection: deny`` la richiesta può finire su uno qualunque): il prezzo è quello del
provider più caro. Non lo copre se un provider fattura sopra il prezzo pubblicato o se i prezzi
cambiano durante il comando (si leggono una volta per processo).

Se spesa + prenotazioni aperte + stima superano il tetto: ``BudgetExhausted`` (exit 5) e la
richiesta non parte. Se a non lasciarle posto sono solo le prenotazioni di altri thread, prima si
aspetta che si chiudano: di solito costano molto meno della stima. Arrivata la risposta, il costo
restituito (``usage.cost``) sostituisce la stima; se manca resta la stima. Senza risposta decide il
client: un errore HTTP o una connessione mai aperta liberano la prenotazione (``release``); di una
risposta interrotta (timeout, connessione caduta) si contano l'ingresso e i byte arrivati
(``settle_partial``): la stima intera, con 384.000 token d'uscita, sarebbe cento volte il vero. Ciò
che un fornitore scrive e fattura dopo la caduta non si sa. Un avviso, una sola volta, quando la
spesa arriva all'80% del tetto. Sicuro con i thread (filtro di rilevanza).

Senza ``configure`` (il package usato fuori dalla CLI) non c'è misuratore e il client non prenota:
il tetto lo mette chi lo usa.

Listino, pubblico e senza chiave, letto una volta per processo alla prima prenotazione:
``GET {api_base}/models``; un modello che lì non c'è si cerca in ``{api_base}/embeddings/models``
(i modelli di embedding); per ogni modello ``GET {api_base}/models/{id}/endpoints``. Prezzi in
USD per token, come testo. Modello assente (da entrambi gli elenchi ben formati, o 404 di
``/embeddings/models`` o degli endpoint) o prezzo che non è un numero finito ≥ 0:
``ConfigError`` (exit 2). Rete, timeout, 408, 409, 429, 5xx o corpo malformato dopo i tentativi
del client (``openrouter.max_retries``, stesse attese), o un altro 4xx subito:
``LLMUnavailable`` (exit 3). L'unico accesso alla rete del modulo è ``_http_get_json``, che i
test sostituiscono.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import CancelledError
from dataclasses import dataclass
from functools import reduce
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import quote

from paperhunter.errors import BudgetExhausted, ConfigError, DataError, LLMUnavailable
from paperhunter.utils import call_log

logger = logging.getLogger("paperhunter.cost")

# Token di template e speciali per richiesta, e per ogni testo inviato.
MARGIN_TOKENS = 1024
MARGIN_TOKENS_PER_TEXT = 16
# Quota del tetto oltre la quale si avvisa (una volta per misuratore).
WARN_SHARE = 0.8
# Timeout di una lettura del listino (secondi).
PRICE_TIMEOUT_S = 30.0
MODELS_PATH = "/models"
EMBEDDING_MODELS_PATH = "/embeddings/models"
ENDPOINTS_PATH = "/models/{model}/endpoints"
# Codici HTTP transitori sotto il 500 (gli stessi del client).
_TRANSIENT_STATUS = frozenset({408, 409, 429})
# Prezzi d'ingresso oltre a ``prompt``: lettura e scrittura in cache (``input_cache_write_1h``).
_INPUT_CACHE_PREFIX = "input_cache"


# ============================================================================
# Prezzi
# ============================================================================

@dataclass(frozen=True)
class Price:
    """Prezzi di un modello in USD: per token d'ingresso, per token d'uscita e per richiesta.

    Per il misuratore (``price_for``) sono i più alti tra listino, fasce e provider; per la
    proiezione di ``usage`` (``base_price_for``) quelli base del listino.
    """

    model: str
    prompt: float
    completion: float
    request: float = 0.0

    def estimate(self, input_tokens: int, output_tokens: int) -> float:
        """Costo di una richiesta con questi token."""
        return input_tokens * self.prompt + output_tokens * self.completion + self.request

    def project(self, prompt_tokens: int, completion_tokens: int, requests: int) -> float:
        """Costo di token e richieste dati (``usage --model``)."""
        return (prompt_tokens * self.prompt + completion_tokens * self.completion
                + requests * self.request)

    def highest(self, other: Price) -> Price:
        """Per campo, il più alto dei due."""
        return Price(self.model, max(self.prompt, other.prompt),
                     max(self.completion, other.completion), max(self.request, other.request))


def _price_value(model: str, pricing: Mapping[str, Any], name: str, required: bool,
                 where: str) -> float:
    """Un prezzo (testo o numero, USD per token): finito e ≥ 0, altrimenti ``ConfigError``;
    un facoltativo assente vale 0."""
    raw = pricing.get(name)
    if raw is None:
        if required:
            raise ConfigError(f"{where}: il modello {model} non ha il prezzo {name}.")
        return 0.0
    value: Optional[float] = None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        value = float(raw)
    elif isinstance(raw, str):
        try:
            value = float(raw.strip())
        except ValueError:
            value = None
    if value is None or not math.isfinite(value) or value < 0:
        raise ConfigError(
            f"{where}: prezzo {name} del modello {model} non valido ({raw!r}): "
            "serve un numero finito ≥ 0."
        )
    return value


def _tier(model: str, pricing: Mapping[str, Any], required: Sequence[str], where: str) -> Price:
    """I prezzi più alti di una fascia: ingresso, uscita, richiesta."""
    inputs = ["prompt"] + sorted(k for k in pricing if str(k).startswith(_INPUT_CACHE_PREFIX))
    return Price(
        model=model,
        prompt=max(_price_value(model, pricing, k, k in required, where) for k in inputs),
        completion=max(_price_value(model, pricing, k, k in required, where)
                       for k in ("completion", "internal_reasoning")),
        request=_price_value(model, pricing, "request", False, where),
    )


def _required(kind: str) -> tuple[str, ...]:
    """Prezzi obbligatori: ``completion`` solo per la chat."""
    return ("prompt", "completion") if kind == "chat" else ("prompt",)


def _pricing(model: str, holder: Mapping[str, Any], where: str) -> Mapping[str, Any]:
    pricing = holder.get("pricing")
    if not isinstance(pricing, Mapping):
        raise ConfigError(f"{where}: il modello {model} non ha prezzi.")
    return pricing


def price_from_pricing(model: str, pricing: Mapping[str, Any], kind: str,
                       where: str = "Listino OpenRouter") -> Price:
    """I prezzi più alti di un blocco ``pricing``: base e ogni voce di ``overrides``."""
    price = _tier(model, pricing, _required(kind), where)
    overrides = pricing.get("overrides")
    if overrides is None:
        return price
    if not isinstance(overrides, list) or not all(isinstance(o, Mapping) for o in overrides):
        raise ConfigError(f"{where}: overrides del modello {model} non valide.")
    for override in overrides:
        price = price.highest(_tier(model, override, (), where))
    return price


def price_from_listing(model: str, entry: Mapping[str, Any], kind: str) -> Price:
    """I prezzi più alti di una voce del listino (``completion`` obbligatorio per la chat)."""
    return price_from_pricing(model, _pricing(model, entry, "Listino OpenRouter"), kind)


def base_price_from_listing(model: str, entry: Mapping[str, Any], kind: str) -> Price:
    """I prezzi base di una voce del listino: ``prompt``, ``completion``, ``request``."""
    where = "Listino OpenRouter"
    pricing = _pricing(model, entry, where)
    required = _required(kind)
    return Price(model, *(_price_value(model, pricing, k, k in required, where)
                          for k in ("prompt", "completion", "request")))


class _BadListing(ValueError):
    """Corpo del listino non nella forma attesa: guasto transitorio, come una risposta 200
    malformata del client."""


def _http_get_json(url: str, timeout: float) -> Any:
    """Una GET senza chiave e il suo corpo JSON. Unico accesso alla rete del modulo.

    Solleva ``httpx.HTTPStatusError`` per un codice d'errore, ``httpx.TransportError`` per rete
    e timeout, ``ValueError`` per un corpo non JSON.
    """
    import httpx

    with httpx.Client(timeout=timeout, follow_redirects=False) as http:
        response = http.get(url, headers={"Accept": "application/json"})
    response.raise_for_status()
    return response.json()


@dataclass(frozen=True)
class _Listing:
    """Le voci di un listino: per ``id`` e per ``canonical_slug`` (più voci per nome)."""

    by_id: dict[str, list[Mapping[str, Any]]]
    by_alias: dict[str, list[Mapping[str, Any]]]

    def find(self, model: str) -> list[Mapping[str, Any]]:
        """Le voci con ``id`` uguale a ``model``; se nessuna, quelle con lo stesso
        ``canonical_slug`` (l'id esatto vince)."""
        return self.by_id.get(model) or self.by_alias.get(model) or []


def _parse_listing(body: Any) -> _Listing:
    data = body.get("data") if isinstance(body, Mapping) else None
    if not isinstance(data, list):
        raise _BadListing("listino senza la lista data")
    by_id: dict[str, list[Mapping[str, Any]]] = {}
    by_alias: dict[str, list[Mapping[str, Any]]] = {}
    for entry in data:
        if not isinstance(entry, Mapping):
            continue
        model_id = entry.get("id")
        if isinstance(model_id, str) and model_id:
            by_id.setdefault(model_id, []).append(entry)
        slug = entry.get("canonical_slug")
        if isinstance(slug, str) and slug:
            by_alias.setdefault(slug, []).append(entry)
    return _Listing(by_id, by_alias)


def _parse_endpoints(body: Any) -> list[Mapping[str, Any]]:
    """Gli endpoint (provider) di un modello: ``data.endpoints``, ognuno un oggetto."""
    data = body.get("data") if isinstance(body, Mapping) else None
    endpoints = data.get("endpoints") if isinstance(data, Mapping) else None
    if not isinstance(endpoints, list) or not all(isinstance(e, Mapping) for e in endpoints):
        raise _BadListing("endpoint senza la lista data.endpoints")
    return list(endpoints)


def _is_transient(exc: BaseException) -> bool:
    """Rete, timeout, 408, 409, 429, 5xx e corpo malformato; gli altri 4xx no."""
    import httpx

    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status in _TRANSIENT_STATUS or status >= 500
    return True


_ABSENT = object()  # risposta 404: il chiamante decide (modello assente)


def _fetch(url: str, parse: Callable[[Any], Any], *, not_found_ok: bool = False) -> Any:
    """Una lettura pubblica di OpenRouter, con i tentativi del client sui guasti transitori.

    Un 404 con ``not_found_ok`` restituisce ``_ABSENT``; un altro errore non transitorio (4xx)
    è ``LLMUnavailable`` subito; un guasto transitorio (rete, timeout, 408, 409, 429, 5xx, corpo
    malformato) si ritenta, poi ``LLMUnavailable``.
    """
    import httpx

    from paperhunter.config import settings
    from paperhunter.llm import client

    retries = settings.openrouter.max_retries
    attempt = 1
    while True:
        try:
            return parse(_http_get_json(url, PRICE_TIMEOUT_S))
        except httpx.InvalidURL as exc:
            raise ConfigError(
                f"Listino OpenRouter: URL non valido {url!r} (openrouter.api_base): {exc}"
            ) from exc
        except (httpx.HTTPError, OSError, ValueError) as exc:
            if (not_found_ok and isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code == 404):
                return _ABSENT
            detail = client._describe(exc)
            if not _is_transient(exc):
                raise LLMUnavailable(
                    f"Listino dei prezzi di OpenRouter rifiutato ({url}): {detail}"
                ) from exc
            if attempt > retries:
                raise LLMUnavailable(
                    f"Listino dei prezzi di OpenRouter non disponibile dopo "
                    f"{client._attempts(attempt)} ({url}): {detail}"
                ) from exc
            delay = client._delay(attempt, 2.0, 60.0)
            logger.warning("Listino OpenRouter (%s): guasto transitorio %s; tentativo %d di %d "
                           "tra %.0fs.", url, type(exc).__name__, attempt + 1, retries + 1, delay)
            client._sleep(delay)
            attempt += 1


_price_lock = threading.Lock()
# URL → listino (``_Listing``) o endpoint di un modello (lista), letti una volta per processo.
_listings: dict[str, Any] = {}


def _cached(url: str, parse: Callable[[Any], Any], *, not_found_ok: bool = False) -> Any:
    """La lettura di ``url``, fatta alla prima richiesta (chiamare sotto ``_price_lock``)."""
    if url not in _listings:
        _listings[url] = _fetch(url, parse, not_found_ok=not_found_ok)
    return _listings[url]


def _base_url(api_base: Optional[str]) -> str:
    if api_base is None:
        from paperhunter.config import settings

        api_base = settings.openrouter.api_base
    return api_base.rstrip("/")


def _listing_entries(base: str, model: str) -> list[Mapping[str, Any]]:
    """Le voci di ``model``: prima ``/models``, poi ``/embeddings/models`` (sotto il lock).

    Raises:
        ConfigError: assente da entrambi (un 404 di ``/embeddings/models`` vale elenco vuoto).
    """
    entries = _cached(base + MODELS_PATH, _parse_listing).find(model)
    if not entries:
        secondary = _cached(base + EMBEDDING_MODELS_PATH, _parse_listing, not_found_ok=True)
        entries = [] if secondary is _ABSENT else secondary.find(model)
    if not entries:
        raise ConfigError(
            f"Il modello {model} non è nel listino di OpenRouter ({base}{MODELS_PATH}, "
            f"{base}{EMBEDDING_MODELS_PATH}): controlla lo slug in config.yaml "
            "(openrouter.chat_model, openrouter.role_models, embedding.model)."
        )
    return entries


def output_limit(model: str, api_base: Optional[str] = None) -> Optional[int]:
    """Quanti token può dare in una risposta il fornitore più capiente di ``model``; None senza
    misuratore, o se il listino non lo dice."""
    if _active is None:
        return None
    limits = [endpoint.get("max_completion_tokens") for endpoint in _endpoints(model, api_base)]
    if not limits or not all(isinstance(limit, int) for limit in limits):
        return None
    return max(limits)


def providers(model: str, api_base: Optional[str] = None) -> dict[str, str]:
    """I fornitori di ``model``: il nome che hanno in ``call/1`` → quello con cui si chiedono, o si
    escludono. Vuoto senza misuratore."""
    if _active is None:
        return {}
    return {str(endpoint.get("provider_name")).replace(" ", "-"): str(endpoint["tag"]).split("/")[0]
            for endpoint in _endpoints(model, api_base) if endpoint.get("tag")}


def _endpoints(model: str, api_base: Optional[str]) -> list[Mapping[str, Any]]:
    """Gli endpoint di ``model``, letti una volta per processo.

    Raises:
        ConfigError: il modello non è nel listino, o non ha endpoint (404).
        LLMUnavailable: listino o endpoint irraggiungibili dopo i tentativi, o rifiutati.
    """
    base = _base_url(api_base)
    url = base + ENDPOINTS_PATH.format(model=quote(model, safe="/:@"))
    with _price_lock:
        _listing_entries(base, model)
        endpoints = _cached(url, _parse_endpoints, not_found_ok=True)
    if endpoints is _ABSENT:
        raise ConfigError(
            f"Il modello {model} non ha endpoint su OpenRouter (404 da {url}): controlla lo "
            "slug in config.yaml."
        )
    return endpoints


def price_for(model: str, kind: str = "chat", api_base: Optional[str] = None) -> Price:
    """I prezzi del misuratore per ``model``: per campo i più alti tra le voci del listino (con
    le ``overrides``) e gli endpoint del modello (con le loro ``overrides``); con un prezzo massimo
    (``most``) solo gli endpoint che non lo superano: agli altri la richiesta non va. Listino ed
    endpoint si leggono una volta per processo.

    Raises:
        ConfigError: modello assente (dal listino, o 404 degli endpoint) o prezzo non valido.
        LLMUnavailable: listino o endpoint irraggiungibili dopo i tentativi, o rifiutati.
    """
    where = f"Endpoint OpenRouter di {model}"
    offers = [_pricing(model, endpoint, where) for endpoint in _endpoints(model, api_base)]
    if kind == "chat" and (top := most(model, api_base)) is not None:
        prices = [price_from_pricing(model, offer, kind, where) for offer in offers
                  if _price_value(model, offer, "completion", True, where) <= top]
    else:
        with _price_lock:
            entries = _listing_entries(_base_url(api_base), model)
        prices = [*(price_from_listing(model, entry, kind) for entry in entries),
                  *(price_from_pricing(model, offer, kind, where) for offer in offers)]
    return reduce(Price.highest, prices)


def most(model: str, api_base: Optional[str] = None) -> Optional[float]:
    """Quanto si accetta di pagare un token d'uscita di ``model``: ``openrouter.max_price_ratio``
    volte il suo fornitore più economico. None se la config non lo dice, o senza misuratore."""
    from paperhunter.config import settings

    ratio = settings.openrouter.max_price_ratio
    if ratio is None or _active is None:
        return None
    where = f"Endpoint OpenRouter di {model}"
    offers = [_price_value(model, _pricing(model, endpoint, where), "completion", True, where)
              for endpoint in _endpoints(model, api_base)]
    return ratio * min(offers) if offers else None


def base_price_for(model: str, kind: str = "chat", api_base: Optional[str] = None) -> Price:
    """I prezzi base di ``model`` nel listino (né fasce né endpoint), per la proiezione di
    ``usage``; con più voci per lo stesso nome, per campo il più alto.

    Raises:
        ConfigError: modello assente dal listino o prezzo non valido.
        LLMUnavailable: listino irraggiungibile dopo i tentativi, o rifiutato.
    """
    base = _base_url(api_base)
    with _price_lock:
        entries = _listing_entries(base, model)
    price = base_price_from_listing(model, entries[0], kind)
    for entry in entries[1:]:
        price = price.highest(base_price_from_listing(model, entry, kind))
    return price


def between(model: str, tokens: int, output: int = 0, kind: str = "chat") -> tuple[float, float]:
    """Quanto può costare una richiesta: al prezzo di listino, che è di solito quello del fornitore
    meno caro, e a quello del più caro, che è il prezzo con cui si conta il tetto di spesa."""
    low, top = (price(model, kind).estimate(tokens, output)
                for price in (base_price_for, price_for))
    return low, top


def estimate_input_tokens(texts: Iterable[str]) -> int:
    """Tetto ai token d'ingresso: byte UTF-8 dei testi più i margini fissi."""
    total = count = 0
    for text in texts:
        total += len(str(text).encode("utf-8", "surrogatepass"))
        count += 1
    return total + MARGIN_TOKENS + MARGIN_TOKENS_PER_TEXT * count


def configured_models(settings: Any = None) -> list[tuple[str, str]]:
    """(modello, tipo) dei modelli configurati: ``openrouter.chat_model``, i valori di
    ``openrouter.role_models`` (chat) ed ``embedding.model``."""
    if settings is None:
        from paperhunter.config import settings as current

        settings = current
    chat = [settings.openrouter.chat_model, *settings.openrouter.role_models.values()]
    models = dict.fromkeys((model, "chat") for model in chat if model)
    if settings.embedding.model:
        models[(settings.embedding.model, "embedding")] = None
    return list(models)


def initial_spend(path: Path, stage: str, api_base: Optional[str] = None) -> float:
    """La spesa già registrata in ``calls.jsonl`` per lo ``stage`` dato (un file assente: 0).

    Per riga: il costo; senza costo ma con token, i token ai prezzi del misuratore
    (``price_for``); senza costo e senza token, 0 (limite noto: una richiesta senza risposta che
    nel suo processo contava la stima).

    Raises:
        DataError: una riga che non è ``call/1`` o una spesa che trabocca (percorso e riga).
        ConfigError, LLMUnavailable: da ``price_for``, per una riga senza costo.
    """
    from paperhunter.models import CallRecord

    path = Path(path)
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return 0.0
    except OSError as exc:
        raise DataError(f"{path}: non letto ({exc}).") from exc
    costs: list[float] = []
    running = 0.0
    for number, line in enumerate(data.split(b"\n"), start=1):
        if not line.strip():
            continue
        try:
            row = CallRecord.from_line(line)
        except ValueError as exc:
            first = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            raise DataError(f"{path}, riga {number}: non è una riga call/1 ({first}).") from exc
        if row.stage != stage:
            continue
        if row.cost is not None:
            cost = float(row.cost)
        elif row.tokens.prompt is None and row.tokens.completion is None:
            continue
        else:
            price = price_for(row.model_requested, row.kind, api_base)
            cost = price.estimate(row.tokens.prompt or 0, row.tokens.completion or 0)
        running += cost
        if not math.isfinite(running):
            raise DataError(f"{path}, riga {number}: la spesa di {stage} trabocca.")
        costs.append(cost)
    try:
        return math.fsum(costs)
    except OverflowError as exc:
        raise DataError(f"{path}: la spesa di {stage} trabocca.") from exc


# ============================================================================
# Misuratore
# ============================================================================

class Reservation:
    """Una prenotazione aperta; si chiude una volta sola (le chiusure dopo la prima non
    contano)."""

    __slots__ = ("_meter", "_key", "estimate", "_partial")

    def __init__(self, meter: Optional[CostMeter], key: int, estimate: float,
                 partial: Optional[Callable[[int], float]] = None) -> None:
        self._meter = meter
        self._key = key
        self.estimate = estimate
        self._partial = partial

    def settle(self, cost: Optional[float]) -> None:
        """Il costo della richiesta sostituisce la stima; se manca (None) resta la stima."""
        if self._meter is not None:
            self._meter._close(self._key, self.estimate if cost is None else cost)

    def settle_partial(self, received: int) -> None:
        """Una risposta interrotta dopo ``received`` byte: un token ne ha almeno uno."""
        self.settle(self._partial(received) if self._partial else None)

    def release(self) -> None:
        """Richiesta che non costa (errore HTTP, connessione mai aperta): si libera."""
        if self._meter is not None:
            self._meter._close(self._key, 0.0)


# Prenotazione senza misuratore (package usato fuori dalla CLI).
NO_RESERVATION = Reservation(None, 0, 0.0)


class CostMeter:
    """Spesa e prenotazioni del comando rispetto al tetto (in €, 1 $ = 1 €; infinito: nessun
    tetto).

    ``calls_path`` e ``stage``: da dove leggere la spesa iniziale (``initial_spend``);
    ``models``: i modelli da risolvere prima della prima prenotazione. Entrambe le cose si fanno
    una volta, alla prima prenotazione o alla prima lettura di ``spent``.
    """

    def __init__(self, cap: float, *, spent: float = 0.0, source: str = "",
                 command: Optional[str] = None, run_id: Optional[str] = None,
                 calls_path: Optional[Path] = None, stage: Optional[str] = None,
                 models: Sequence[tuple[str, str]] = ()) -> None:
        self.cap = float(cap)
        self.source = source
        self.command = command
        self.run_id = run_id
        self._spent = float(spent)
        self._calls_path = calls_path
        self._stage = stage or command or ""
        self._models = tuple(models)
        self._loaded = calls_path is None
        self._primed = not self._models
        self._open: dict[int, float] = {}
        self._owner: dict[int, int] = {}  # il thread di ogni prenotazione aperta
        self._seq = 0
        self._stopped = False
        self._lock = threading.Lock()
        self._closed = threading.Condition(self._lock)  # una prenotazione in meno, o ``stop``
        self._prepare_lock = threading.Lock()
        self._warned = 0  # gli avvisi dati: uno col tetto, uno per euro senza

    @property
    def loaded(self) -> bool:
        """Spesa iniziale già letta (``spent`` non legge più nulla)."""
        return self._loaded

    @property
    def spent(self) -> float:
        """Spesa del comando: iniziale (letta qui, la prima volta) più quella del processo."""
        self._load()
        with self._lock:
            return self._spent

    @property
    def reserved(self) -> float:
        """Somma delle prenotazioni aperte."""
        with self._lock:
            return math.fsum(self._open.values())

    def _load(self, api_base: Optional[str] = None) -> None:
        """Legge la spesa iniziale, una volta."""
        if self._loaded:
            return
        with self._prepare_lock:
            if not self._loaded:
                assert self._calls_path is not None
                initial = initial_spend(self._calls_path, self._stage, api_base)
                with self._lock:
                    self._spent += initial
                self._loaded = True

    def prepare(self, api_base: Optional[str] = None) -> None:
        """Prima della prima prenotazione: prezzi di tutti i modelli configurati, poi la spesa
        iniziale (e l'avviso, se è già oltre l'80%).

        Raises:
            ConfigError, LLMUnavailable: da ``price_for``.
            DataError: da ``initial_spend``.
        """
        if not self._primed:
            with self._prepare_lock:
                if not self._primed:
                    for model, kind in self._models:
                        price_for(model, kind, api_base)
                    self._primed = True
        self._load(api_base)
        self._check_warning()

    def reserve(self, *, kind: str, model: str, texts: Iterable[str], max_tokens: int,
                api_base: Optional[str] = None) -> Reservation:
        """Prenota la stima di una richiesta (``kind`` chat o embedding) prima di farla.

        Raises:
            BudgetExhausted: la richiesta porterebbe spesa e prenotazioni oltre il tetto.
            ConfigError, LLMUnavailable, DataError: da ``prepare`` e ``price_for``.
        """
        self.prepare(api_base)
        price = price_for(model, kind, api_base)
        tokens = estimate_input_tokens(texts)
        return self.hold(price.estimate(tokens, max(0, int(max_tokens))), model=model,
                         api_base=api_base, partial=lambda received: price.estimate(
                             tokens, received))

    def hold(self, estimate: float, *, model: str = "?", api_base: Optional[str] = None,
             partial: Optional[Callable[[int], float]] = None) -> Reservation:
        """Apre una prenotazione di ``estimate``, appena c'è posto, o ``BudgetExhausted`` senza
        aprirla; ``CancelledError`` dopo ``stop``."""
        self.prepare(api_base)
        me = threading.get_ident()
        with self._closed:
            while not self._stopped:
                reserved = math.fsum(self._open.values())
                if self._spent + reserved + estimate <= self.cap:
                    self._seq += 1
                    self._open[self._seq], self._owner[self._seq] = estimate, me
                    return Reservation(self, self._seq, estimate, partial)
                mine = math.fsum(held for key, held in self._open.items() if self._owner[key] == me)
                if self._spent + mine + estimate > self.cap:
                    raise BudgetExhausted(self._exhausted(estimate, reserved, model))
                self._closed.wait()
        raise CancelledError("il comando si sta fermando: niente più richieste")

    def stop(self) -> None:
        """Da qui non si prenota più niente; chi aspettava il suo posto smette."""
        with self._closed:
            self._stopped = True
            self._closed.notify_all()

    def _close(self, key: int, cost: float) -> None:
        with self._closed:
            if self._open.pop(key, None) is None:
                return
            del self._owner[key]
            self._spent += cost
            self._closed.notify_all()
        self._check_warning()

    def _check_warning(self) -> None:
        free = math.isinf(self.cap)
        with self._lock:
            spent = self._spent
            due = int(spent) if free else int(spent >= WARN_SHARE * self.cap)
            if due <= self._warned:
                return
            self._warned = due
        what = self.command or "(comando)", self.run_id or "(senza run)"
        if free:
            logger.warning("Spesa di %s nel run %s: %.2f €, senza tetto.", *what, spent)
            return
        logger.warning(
            "Spesa di %s nel run %s: %.4f € di %.2f € (%s), oltre l'%d%% del tetto.",
            *what, spent, self.cap, self.source or "tetto", round(WARN_SHARE * 100),
        )

    def _exhausted(self, estimate: float, reserved: float, model: str) -> str:
        run, hint = self.run_id or "(senza run)", "rilancia con --budget-eur <tetto più alto>"
        if self.command == "write" and self.run_id:
            from paperhunter import corpora
            from paperhunter.runs import checkpoints

            store = checkpoints.active()
            if store is None or store.saving or store.resuming:
                hint = "riprendi con: " + corpora.command(
                    f"write --resume {self.run_id} --budget-eur <tetto più alto>")
        return (
            f"Tetto di spesa di {self.command or '(comando)'} nel run {run} raggiunto: spesi "
            f"{self._spent:.4f} € e prenotati {reserved:.4f} €; la prossima richiesta "
            f"({model}, stima {estimate:.4f} €) supererebbe il tetto di {self.cap:.2f} € "
            f"({self.source or 'tetto'}). Richiesta non fatta; {hint}."
        )


_active: Optional[CostMeter] = None


def cap_for(command: Optional[str], budget_eur: Optional[float] = None,
            settings: Any = None) -> tuple[float, str]:
    """(tetto in €, da dove viene) per il comando: ``--budget-eur``, poi
    ``budget.commands[comando]``, poi ``budget.default_eur``. Infinito: nessun tetto."""
    if budget_eur is not None:
        return float(budget_eur), "--budget-eur"
    if settings is None:
        from paperhunter.config import settings as current

        settings = current
    budget = settings.budget
    if command is not None and command in budget.commands:
        cap, source = budget.commands[command], f"budget.commands.{command}"
    else:
        cap, source = budget.default_eur, "budget.default_eur"
    return math.inf if cap is None else float(cap), source


def configure(command: Optional[str], budget_eur: Optional[float] = None,
              settings: Any = None) -> CostMeter:
    """Apre il misuratore del processo per ``command``: tetto da ``cap_for``; spesa iniziale
    dalle righe del comando in ``calls.jsonl`` del log attivo (0 senza log) e modelli
    configurati, entrambi solo alla prima prenotazione. Non legge nulla qui."""
    global _active
    cap, source = cap_for(command, budget_eur, settings)
    log = call_log.active()
    _active = CostMeter(
        cap, source=source, command=command,
        run_id=log.run_id if log is not None else None,
        calls_path=log.path if log is not None else None,
        stage=log.default_stage if log is not None else None,
        models=configured_models(settings),
    )
    return _active


def active() -> Optional[CostMeter]:
    """Il misuratore del processo, o None (package usato fuori dalla CLI)."""
    return _active


def stop() -> None:
    """Il comando si ferma: gli altri suoi thread non fanno più richieste a pagamento."""
    if _active is not None:
        _active.stop()


def deactivate() -> None:
    global _active
    _active = None


def reserve(*, kind: str, model: str, texts: Iterable[str], max_tokens: int,
            api_base: Optional[str] = None) -> Reservation:
    """Prenotazione nel misuratore attivo; ``NO_RESERVATION`` senza misuratore."""
    meter = _active
    if meter is None:
        return NO_RESERVATION
    return meter.reserve(kind=kind, model=model, texts=texts, max_tokens=max_tokens,
                         api_base=api_base)
