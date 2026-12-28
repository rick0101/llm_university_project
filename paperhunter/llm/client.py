"""Client OpenRouter per chat ed embedding: richieste, tentativi, errori e log ``call/1``.

``OpenRouterChat`` (LlamaIndex ``CustomLLM``) e ``OpenRouterEmbedding`` (``BaseEmbedding``) usano
l'SDK ``openai`` puntato su OpenRouter, senza tentativi interni dell'SDK (``max_retries=0``): i
tentativi stanno qui. Ogni richiesta HTTP scrive una riga ``call/1`` (anche se fallisce: solo il
tipo d'errore, mai testo dei prompt né chiavi), con il ruolo dell'istanza e il numero del
tentativo in ``attempts``.

Una risposta della chat arriva a pezzi (``stream``): col massimo del ragionamento può volere molti
minuti, e una connessione muta così a lungo cade. ``timeout`` sono i secondi senza ricevere niente
(OpenRouter dà un segno di vita anche mentre il modello pensa), non la durata della risposta. Una
risposta che si interrompe prima della fine, o che dopo un'ora non è finita, è un guasto
transitorio; se a interromperla è un errore che porta un codice HTTP, vale come quell'errore.

Corpo delle richieste chat: ``extra_body.reasoning`` = ``{"effort": high|max}`` con il thinking,
``{"enabled": false}`` senza; ``provider.data_collection = "deny"``; ``usage.include = true``. Gli
embedding mandano ``provider.data_collection = "deny"``.

Errori (classificati per tipo d'eccezione, codice HTTP e corpo strutturato dell'errore, mai
per sottostringhe del messaggio):

- transitori: connessione, timeout, HTTP 408, 409, 429 e 5xx (la politica dei tentativi
  dell'SDK), un errore o una caduta a metà della risposta, ``finish_reason`` ``error``, risposta
  200 malformata (non JSON, campi mancanti o di tipo sbagliato, componenti dei vettori non
  numeriche) o senza testo, choices o vettori. Si
  ritenta la stessa richiesta fino al tetto (``min(max_retries della chiamata, max_retries
  dell'istanza)``, attese esponenziali con ``_sleep``), poi ``LLMUnavailable`` (chat) o
  ``EmbeddingError`` (embedding), con la causa concatenata. Un guasto che non costa (servizio
  giù, troppe richieste) non conta fra i tentativi finché non si è aspettato ``patience`` secondi
  in tutto: un lavoro di ore non si ferma per una pausa di minuti;
- il 402 «in_flight_budget_exhausted» è transitorio e non costa: OpenRouter impegna il costo massimo
  di ogni richiesta in corso (``max_tokens``), e il credito si libera quando finiscono;
- errore dell'API non transitorio (400, 401, gli altri 402, 404, un 403 che non è di moderazione,
  gli altri 4xx): subito ``LLMUnavailable`` / ``EmbeddingError``. Un 400 a una chat senza thinking si
  riprova prima col ragionamento minimo (``low``): certi modelli non lo sanno spegnere;
- rifiuto della chat (403 con i metadati di moderazione di OpenRouter, ``finish_reason``
  ``content_filter``): ``LLMRefusal``, non tipizzato, registrato nella riga con il suo tipo;
- uscita troncata che le continuazioni non completano (ancora troncata, o una continuazione
  vuota): ``RuntimeError`` non tipizzato, senza tentativi;
- numero di vettori o dimensione diversi da quelli attesi (``dimensions`` =
  ``qdrant.embedding_dimension``): subito ``EmbeddingError``.

``max_tokens`` non supera ciò che può dare il fornitore più capiente del modello, se c'è un
misuratore (il listino lo legge lui). C'è chi dichiara un limite e ne ha uno più basso: la risposta
finisce (``length``) prima dei token chiesti. Quel fornitore, per quel modello, non si usa più fino
alla fine del processo (``provider.ignore``), se ne restano abbastanza; e se il testo manca la
domanda si rifà com'era.

La chat non restituisce mai testo vuoto. Con il thinking, a una risposta senza testo visibile si
rifà la stessa domanda, una volta; se il ragionamento ha finito i token (``length``), o il testo
manca ancora, la si rifà con meno ragionamento (``fallback``): da ``max`` a ``high``, poi senza.
``finish_reason == "length"`` con un testo porta a fino a ``max_continuation_attempts``
continuazioni senza thinking (``continuation``).

Tetto di spesa: ogni richiesta HTTP (tentativi, recupero e continuazioni compresi)
prenota prima la sua stima nel misuratore del comando (``cost_meter.reserve``); oltre il tetto
``BudgetExhausted`` (exit 5) e la richiesta non parte, senza riga ``call/1``. Nessun ciclo dei
tentativi lo ritenta: non è tra le eccezioni esaminate. Alla fine della richiesta: con una
risposta il suo costo (o la stima, se manca); senza, la prenotazione si libera per un errore HTTP
(4xx, 5xx: il provider ha risposto) o una connessione mai aperta, e per un timeout, una
connessione caduta o un altro errore si contano l'ingresso e ciò che è arrivato.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator, Mapping
from typing import Any, Generator, Optional

import httpx
import openai
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import CompletionResponse, LLMMetadata
from llama_index.core.llms.callbacks import llm_completion_callback
from llama_index.core.llms.custom import CustomLLM
from pydantic import Field, PrivateAttr

from paperhunter.errors import EmbeddingError, LLMUnavailable
from paperhunter.llm import cost_meter
from paperhunter.utils import call_log
from paperhunter.utils.logging_setup import get_logger

logger = get_logger(__name__)

OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"

# Eccezioni che il ciclo dei tentativi esamina; le altre salgono come sono.
_EXAMINED = (openai.APIError, httpx.RequestError, TimeoutError, ConnectionError)
# Codici HTTP transitori sotto il 500 (come la politica dei tentativi dell'SDK openai).
_TRANSIENT_STATUS = frozenset({408, 409, 429})
# HTTP: è questa richiesta che non va, non il servizio.
_REJECTED_STATUS = frozenset({400, 413, 422})
# L'errore dell'SDK di ogni codice; gli altri 5xx sono ``InternalServerError``.
_STATUS_ERRORS: dict[int, type[openai.APIStatusError]] = {
    400: openai.BadRequestError, 401: openai.AuthenticationError,
    403: openai.PermissionDeniedError, 404: openai.NotFoundError, 409: openai.ConflictError,
    422: openai.UnprocessableEntityError, 429: openai.RateLimitError}
# Una risposta vuota perché il ragionamento ha finito i token si richiede con questo livello.
_LESS = {"max": "high"}
# Modello → i fornitori che hanno tagliato una risposta prima dei token chiesti.
_cutters: dict[str, frozenset[str]] = {}
_CUTS = 3  # quante volte una domanda si rifà com'era perché l'hanno tagliata
# Errori di rete per cui la richiesta non è partita: la connessione non si è mai aperta.
_NOT_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, ConnectionRefusedError)
# Errori di lettura di una risposta 200 malformata (corpo non JSON, campi mancanti o di tipo
# sbagliato): diventano ``BadResponse``.
_MALFORMED = (AttributeError, TypeError, KeyError, ValueError, IndexError)

_LONGEST_S = 3600.0  # secondi di una risposta; di 4.600 vere, la più lunga ne ha presi 650


class LLMRefusal(RuntimeError):
    """Rifiuto del modello o del provider: 403 di moderazione o ``finish_reason``
    ``content_filter``.

    Non tipizzato: non ferma il comando; il chiamante lo tratta come una risposta non usabile
    (i ripieghi per le risposte malformate).
    """


class BadResponse(RuntimeError):
    """Risposta HTTP 200 non usabile: malformata o con ``finish_reason`` ``error``.

    Guasto transitorio del provider: si ritenta, poi ``LLMUnavailable`` / ``EmbeddingError``.
    """


class EmptyResponse(BadResponse):
    """Risposta senza testo visibile, senza choices o senza vettori: guasto transitorio."""


def _sleep(seconds: float) -> None:
    """Attesa tra due tentativi (sostituibile nei test)."""
    time.sleep(seconds)


def _delay(attempt: int, base_delay: float, max_delay: float) -> float:
    """Attesa prima del tentativo ``attempt + 1``: esponenziale, con tetto ``max_delay``."""
    return max(0.0, min(base_delay * (2 ** min(attempt, 10)), max_delay))


def _attempts(count: int) -> str:
    return f"{count} tentativo" if count == 1 else f"{count} tentativi"


class _Retries:
    """Quante volte si rifà una richiesta, e dopo quanto."""

    def __init__(self, retries: int, base_delay: float, max_delay: float, patience: float) -> None:
        self.left = retries
        self.patience = patience
        self.made = 1  # le richieste fatte
        self._delays = base_delay, max_delay

    def wait(self, exc: BaseException, where: str) -> bool:
        """Aspetta il prossimo tentativo; falso, subito, se non ce ne sono più."""
        delay = _delay(self.made, *self._delays)
        if _not_billed(exc) and self.patience > 0:
            self.patience -= max(1.0, delay)
            left = f"si riprova, ancora per {max(0.0, self.patience) / 60:.0f} minuti"
        elif self.left > 0:
            self.left -= 1
            left = f"altri {_attempts(self.left + 1)}"
        else:
            return False
        what = ("il credito è tutto impegnato dalle richieste in corso" if _is_in_flight(exc)
                else f"guasto transitorio {type(exc).__name__}")
        logger.warning("OpenRouter (%s): %s; %s, tra %.0fs.", where, what, left, delay)
        _sleep(delay)
        self.made += 1
        return True


def _is_transient(exc: BaseException) -> bool:
    """Guasto transitorio: rete, timeout, 408, 409, 429, 5xx, risposta 200 non usabile, errore a
    metà della risposta."""
    if isinstance(exc, (BadResponse, openai.APIConnectionError, httpx.RequestError, TimeoutError,
                        ConnectionError)):
        return True  # APITimeoutError è una APIConnectionError
    if type(exc) is openai.APIError:
        return True  # l'SDK dà questo per un errore arrivato a risposta cominciata
    if isinstance(exc, openai.APIStatusError):
        return _is_transient_status(exc.status_code) or _is_in_flight(exc)
    return False


def _is_transient_status(code: int) -> bool:
    return code in _TRANSIENT_STATUS or code >= 500


def _status_error(exc: openai.APIError, received: int) -> Optional[openai.APIStatusError]:
    """L'errore HTTP che un errore a risposta cominciata porta nel suo ``code``. None se non ne ha, o
    se il guasto è transitorio ma qualcosa (``received``) era già arrivato: si paga."""
    if type(exc) is not openai.APIError or not isinstance(exc.body, Mapping):
        return None
    found = str(exc.body.get("code"))
    code = int(found) if found.isdecimal() else 0
    if not 400 <= code < 600 or received and _is_transient_status(code):
        return None
    kind = _STATUS_ERRORS.get(
        code, openai.InternalServerError if code >= 500 else openai.APIStatusError)
    return kind(exc.message, response=httpx.Response(code, request=exc.request), body=exc.body)


def about_the_request(exc: LLMUnavailable) -> bool:
    """Se il servizio risponde, e a questa domanda no: respinta, o senza mai una risposta usabile.
    Chi ha altre domande da fare può andare avanti."""
    cause = exc.__cause__
    return isinstance(cause, BadResponse) or (
        getattr(cause, "status_code", None) in _REJECTED_STATUS)


def _metadata(exc: BaseException) -> Mapping[str, Any]:
    """``metadata`` di un errore di OpenRouter. L'SDK mette in ``body`` l'oggetto ``error`` (o il
    corpo intero)."""
    body = getattr(exc, "body", None)
    if isinstance(body, Mapping) and isinstance(body.get("error"), Mapping):
        body = body["error"]
    metadata = body.get("metadata") if isinstance(body, Mapping) else None
    return metadata if isinstance(metadata, Mapping) else {}


def _is_moderation(exc: openai.APIStatusError) -> bool:
    """403 di moderazione: ``metadata`` ha ``reasons`` o ``flagged_input``."""
    return not _metadata(exc).keys().isdisjoint(("reasons", "flagged_input"))


def _is_in_flight(exc: BaseException) -> bool:
    """402 perché le richieste in corso impegnano tutto il credito, non perché è finito."""
    return _metadata(exc).get("reason") == "in_flight_budget_exhausted"


def _describe(exc: BaseException, secret: str = "") -> str:
    """Tipo, codice HTTP e messaggio (accorciato, con la chiave oscurata) di un errore."""
    status = getattr(exc, "status_code", None)
    text = type(exc).__name__ + (f" {status}" if isinstance(status, int) else "")
    detail = " ".join(str(exc).split())
    if secret:
        detail = detail.replace(secret, "***")
    return f"{text}: {detail[:300]}" if detail else text


def _not_billed(exc: Optional[BaseException]) -> bool:
    """Una richiesta senza risposta che non costa: il provider ha risposto con un errore HTTP,
    o la connessione non si è mai aperta (``httpx.ConnectError``, ``ConnectTimeout``,
    ``PoolTimeout`` o ``ConnectionRefusedError`` tra le cause). Un timeout, una connessione
    caduta o un altro errore: la richiesta può essere partita e fatturata."""
    if isinstance(exc, openai.APIStatusError):
        return True
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, _NOT_SENT):
            return True
        seen.add(id(exc))
        exc = exc.__cause__
    return False


def _close(reservation: cost_meter.Reservation, response: Any, usage: Any = None,
           error: Optional[BaseException] = None, received: int = 0) -> None:
    """Chiude la prenotazione di una richiesta col suo costo. Se non lo si sa: la stima, per una
    risposta arrivata tutta; niente, se la richiesta non costa (``_not_billed``); se no l'ingresso e
    i byte ricevuti."""
    cost = None if response is None else call_log.response_cost(response, usage)
    if cost is not None or error is None:
        reservation.settle(cost)
    elif _not_billed(error) and not received:
        reservation.release()
    else:
        reservation.settle_partial(received)


class _Limited(httpx.SyncByteStream):
    """I byte di una risposta, per un'ora al più. Un fornitore bloccato può mandare solo segni di
    vita, che l'SDK salta e per ``timeout`` sono già qualcosa: si aspetterebbe per sempre."""

    def __init__(self, stream: httpx.SyncByteStream) -> None:
        self._stream, self._until = stream, time.monotonic() + _LONGEST_S

    def __iter__(self) -> Iterator[bytes]:
        for part in self._stream:
            if time.monotonic() > self._until:
                raise httpx.ReadTimeout(f"dopo {_LONGEST_S / 60:.0f} minuti non è finita")
            yield part

    def close(self) -> None:
        self._stream.close()


class _Answer:
    """Una risposta della chat, messa insieme man mano che arriva: resta ciò che è arrivato anche se
    si interrompe."""

    def __init__(self) -> None:
        self.text = ""
        self.received = 0  # byte di testo e di ragionamento
        self.finish_reason: Optional[str] = None
        self.usage: Any = None
        self.model: Optional[str] = None
        self.provider: Optional[str] = None

    def receive(self, stream: Any) -> None:
        """Legge ``stream`` fino in fondo.

        Raises:
            EmptyResponse: nessuna choice.
            BadResponse: un pezzo malformato, o la fine che manca.
        """
        parts: list[str] = []
        choices = 0
        try:
            try:
                stream.response.stream = _Limited(stream.response.stream)
                for chunk in stream:
                    self.model = getattr(chunk, "model", None) or self.model
                    self.provider = call_log.provider_of(chunk) or self.provider
                    self.usage = getattr(chunk, "usage", None) or self.usage  # viene per ultimo
                    for choice in chunk.choices[:1]:
                        choices += 1
                        parts.append(choice.delta.content or "")
                        thought = getattr(choice.delta, "reasoning", None) or ""
                        self.received += len((parts[-1] + thought).encode("utf-8", "replace"))
                        self.finish_reason = choice.finish_reason or self.finish_reason
            finally:
                stream.close()
            # Un carattere può arrivare mezzo in un pezzo e mezzo in quello dopo.
            self.text = "".join(parts).encode("utf-16", "surrogatepass").decode("utf-16", "replace")
        except _MALFORMED as exc:
            raise BadResponse(f"risposta malformata ({type(exc).__name__})") from exc
        if not choices:
            raise EmptyResponse("risposta senza choices")
        if not isinstance(self.finish_reason, str):
            raise BadResponse("risposta interrotta prima della fine")


def _usage_dict(usage: Any) -> dict[str, Any]:
    if usage is None:
        return {}
    if isinstance(usage, dict):
        return dict(usage)
    if hasattr(usage, "model_dump"):
        return dict(usage.model_dump())
    return dict(vars(usage))


def _reasoning_tokens(usage: dict[str, Any]) -> int:
    """Token di reasoning fatturati, se la risposta li riporta (solo per la diagnostica)."""
    details = usage.get("completion_tokens_details") or {}
    if not isinstance(details, dict):
        details = getattr(details, "__dict__", {})
    value = details.get("reasoning_tokens", 0) or 0
    return int(value) if isinstance(value, (int, float)) else 0


class OpenRouterChat(CustomLLM):
    """Chat OpenRouter per un ruolo (``role``), con tentativi, recupero e continuazioni.

    ``max_retries`` è il tetto dei tentativi per richiesta (dalla config); una chiamata può
    chiederne meno con ``complete(prompt, max_retries=...)``.
    """

    model: str = "deepseek/deepseek-v4.1-flash"
    role: Optional[str] = None
    api_base: str = OPENROUTER_API_BASE
    api_key: str = Field(exclude=True, repr=False)
    max_tokens: int = 32768
    timeout: float = 1200.0
    max_retries: int = 2
    thinking_enabled: bool = True
    reasoning_effort: str = "high"
    max_continuation_attempts: int = 2
    base_delay: float = 2.0
    max_delay: float = 120.0
    patience: float = 0.0
    provider_sort: Optional[str] = None
    _client: Any = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        self._client = openai.OpenAI(
            api_key=self.api_key,
            base_url=self.api_base,
            timeout=self.timeout,
            max_retries=0,  # i tentativi sono di questo client, non dell'SDK
        )

    @classmethod
    def class_name(cls) -> str:
        return "OpenRouterChat"

    @property
    def provider(self) -> str:
        return "openrouter"

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=1_000_000,
            num_output=self.max_tokens,
            is_chat_model=False,
            is_function_calling_model=False,
            model_name=self.model,
        )

    # ------------------------------------------------------------------
    # Una richiesta HTTP
    # ------------------------------------------------------------------

    def _build_request(self, prompt: str, effort: Optional[str]) -> dict[str, Any]:
        """Richiesta chat: reasoning a questo livello (None: spento), ``data_collection: deny``,
        usage."""
        reasoning = {"effort": effort} if effort else {"enabled": False}
        provider: dict[str, Any] = {"data_collection": "deny"}
        if self.provider_sort:
            provider["sort"] = self.provider_sort
        if self.model in _cutters:
            provider["ignore"] = sorted(_cutters[self.model])
        if (top := cost_meter.most(self.model, self.api_base)) is not None:
            provider["max_price"] = {"completion": round(top * 1e6, 6)}  # $ per milione
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": min(self.max_tokens, cost_meter.output_limit(
                self.model, self.api_base) or self.max_tokens),
            "stream": True,
            "extra_body": {
                "reasoning": reasoning,
                "provider": provider,
                "usage": {"include": True},
            },
        }

    def _record(self, started: float, **fields: Any) -> None:
        call_log.record_call(kind="chat", role=self.role, model_requested=self.model,
                             started=started, **fields)

    def _call_api(
        self,
        prompt: str,
        *,
        effort: Optional[str] = None,
        continuation: bool = False,
        fallback: bool = False,
        on_empty: str = "return",
        attempt: int = 1,
    ) -> tuple[str, str, dict[str, Any]]:
        """Una richiesta HTTP e la sua riga ``call/1`` (anche se fallisce), senza tentativi.

        ``on_empty`` dice che cosa fa una risposta senza testo visibile: ``"return"`` la
        restituisce (il chiamante fa il recupero), ``"retry"`` solleva ``EmptyResponse``
        (transitoria), ``"fail"`` solleva un ``RuntimeError`` non tipizzato (continuazione vuota).
        Solleva ``BadResponse`` per una risposta malformata o con ``finish_reason`` ``error`` e
        ``LLMRefusal`` per un rifiuto; le eccezioni dell'SDK salgono come sono.
        """
        request = self._build_request(prompt, effort)
        flags = {"continuation": continuation, "fallback": fallback, "attempts": attempt}
        # Tetto di spesa: prenotazione prima della richiesta (BudgetExhausted: non parte).
        reservation = cost_meter.reserve(
            kind="chat", model=self.model, api_base=self.api_base,
            texts=[m["content"] for m in request["messages"]], max_tokens=request["max_tokens"],
        )
        started = time.monotonic()
        answer: Optional[_Answer] = None
        usage: dict[str, Any] | None = None
        finish_reason: Optional[str] = None
        try:
            stream = self._client.chat.completions.create(**request)
            answer = _Answer()
            try:
                answer.receive(stream)
            except openai.APIError as exc:
                if found := _status_error(exc, answer.received):
                    raise found from exc
                raise
            text, finish_reason, usage = (
                answer.text, answer.finish_reason, _usage_dict(answer.usage))
            if finish_reason == "length":
                usage["cut"] = self._is_cut(answer.provider, usage, request["max_tokens"])
            if finish_reason == "content_filter":
                raise LLMRefusal(f"rifiuto del modello {self.model} (finish_reason content_filter)")
            if finish_reason == "error":
                raise BadResponse("il provider ha interrotto la risposta (finish_reason error)")
            if not text.strip() and on_empty == "retry":
                raise EmptyResponse(f"risposta senza testo (finish_reason={finish_reason})")
            if not text.strip() and on_empty == "fail":
                raise RuntimeError(
                    f"Continuation vuota del modello {self.model} (finish_reason="
                    f"{finish_reason}): output troncato rifiutato."
                )
        except openai.PermissionDeniedError as exc:
            _close(reservation, answer, usage, exc, answer.received if answer else 0)
            if not _is_moderation(exc):
                # Un 403 che non è di moderazione (es. limite della chiave): errore dell'API.
                self._record(started, error=exc, **flags)
                raise
            refusal = LLMRefusal(f"rifiuto di moderazione per il modello {self.model} (403)")
            self._record(started, error=refusal, **flags)
            raise refusal from exc
        except BaseException as exc:
            _close(reservation, answer, usage, exc, answer.received if answer else 0)
            self._record(started, response=answer, usage=usage,
                         finish_reason=finish_reason, error=exc, **flags)
            raise
        _close(reservation, answer, usage)
        self._record(started, response=answer, usage=usage, finish_reason=finish_reason,
                     **flags)
        return text, finish_reason, usage

    def _is_cut(self, provider: Optional[str], usage: dict[str, Any], asked: int) -> bool:
        """Se a finire i token è stato il fornitore, prima di quelli chiesti: da ora non si usa."""
        wrote = usage.get("completion_tokens")
        if not isinstance(wrote, int) or wrote >= 0.9 * asked:
            return False
        known = cost_meter.providers(self.model, self.api_base)
        if provider not in known:
            return False
        out = _cutters.get(self.model, frozenset()) | {known[provider]}
        if 2 * len(out) >= len(set(known.values())):
            return False  # ne resterebbero pochi, o nessuno
        logger.warning("%s: %s ha tagliato la risposta a %d token, ne aveva %d; non si usa più",
                       self.model, provider, wrote, asked)
        _cutters[self.model] = out
        return True

    def _request(
        self,
        prompt: str,
        *,
        retries: int,
        base_delay: float,
        max_delay: float,
        effort: Optional[str] = None,
        **call: Any,
    ) -> tuple[str, str, dict[str, Any]]:
        """``_call_api`` con i tentativi sui guasti transitori; poi ``LLMUnavailable``."""
        where = f"ruolo {self.role or '?'}, modello {self.model}"
        again = _Retries(retries, base_delay, max_delay, self.patience)
        while True:
            try:
                return self._call_api(prompt, effort=effort, attempt=again.made, **call)
            except _EXAMINED + (BadResponse,) as exc:
                if effort is None and isinstance(exc, openai.BadRequestError):
                    logger.info("OpenRouter (%s): 400 senza ragionamento, si riprova col minimo",
                                where)
                    effort = "low"
                    continue
                if not _is_transient(exc):
                    raise LLMUnavailable(
                        f"OpenRouter ha rifiutato la richiesta ({where}): "
                        f"{_describe(exc, self.api_key)}"
                    ) from exc
                if not again.wait(exc, where):
                    raise LLMUnavailable(
                        f"OpenRouter non disponibile dopo {_attempts(again.made)} ({where}): "
                        f"{_describe(exc, self.api_key)}"
                    ) from exc

    # ------------------------------------------------------------------
    # Una chiamata logica
    # ------------------------------------------------------------------

    def _policy(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Tentativi e attese della chiamata: ``max_retries`` non supera quello dell'istanza."""
        requested = kwargs.get("max_retries")
        retries = self.max_retries if requested is None else min(int(requested), self.max_retries)
        base_delay = kwargs.get("base_delay")
        max_delay = kwargs.get("max_delay")
        return {
            "retries": max(0, retries),
            "base_delay": self.base_delay if base_delay is None else float(base_delay),
            "max_delay": self.max_delay if max_delay is None else float(max_delay),
        }

    def _continue_without_thinking(
        self,
        prompt: str,
        initial_text: str,
        initial_usage: dict[str, Any],
        policy: dict[str, Any],
    ) -> tuple[str, str, dict[str, Any]]:
        """Completa un'uscita troncata con un numero limitato di continuazioni senza thinking.

        Un'uscita ancora troncata dopo l'ultima continuazione, o una continuazione vuota, è un
        ``RuntimeError`` non tipizzato (risposta non usabile, non un guasto del servizio).
        """
        parts = [initial_text]
        usage = dict(initial_usage)
        for attempt in range(1, self.max_continuation_attempts + 1):
            tail = "".join(parts)[-3000:]
            continuation_prompt = (
                f"{prompt}\n\n--- CONTINUATION {attempt} ---\n"
                "The previous answer was truncated. Continue exactly where it "
                "stopped. Do not restart, summarize, or repeat prior text.\n\n"
                f"LAST VISIBLE TEXT:\n{tail}"
            )
            piece, finish_reason, part_usage = self._request(
                continuation_prompt, continuation=True, on_empty="fail", **policy,
            )
            parts.append(piece)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                usage[key] = int(usage.get(key, 0) or 0) + int(part_usage.get(key, 0) or 0)
            if part_usage.get("cost") is not None or usage.get("cost") is not None:
                usage["cost"] = float(usage.get("cost") or 0) + float(part_usage.get("cost") or 0)
            if finish_reason != "length":
                return "".join(parts), finish_reason, usage

        raise RuntimeError(
            f"Output del modello {self.model} ancora troncato dopo "
            f"{self.max_continuation_attempts} continuation; output rifiutato."
        )

    @llm_completion_callback()
    def complete(
        self,
        prompt: str,
        formatted: bool = False,
        **kwargs: Any,
    ) -> CompletionResponse:
        """Una chiamata: testo mai vuoto. Argomenti facoltativi: ``max_retries``,
        ``base_delay``, ``max_delay`` (tentativi e attese per i guasti transitori)."""
        policy = self._policy(kwargs)
        wanted = effort = self.reasoning_effort if self.thinking_enabled else None
        repeated, cuts = False, 0
        while True:
            text, finish_reason, usage = self._request(
                prompt, effort=effort, fallback=effort != wanted,
                on_empty="return" if effort else "retry", **policy,
            )
            if text.strip():
                break
            # Ragionamento e testo stanno negli stessi token: se li ha finiti tutti il primo, la
            # stessa domanda finirebbe allo stesso modo.
            if usage.get("cut") and cuts < _CUTS:
                cuts += 1  # un altro fornitore la finisce
            elif finish_reason == "length" or repeated:
                effort = _LESS.get(effort or "")
            else:
                repeated = True
            logger.warning(
                "%s (ruolo %s) senza testo (finish_reason=%s, %d token di ragionamento): si "
                "richiede con ragionamento %s.", self.model, self.role or "?", finish_reason,
                _reasoning_tokens(usage), effort or "spento",
            )

        if finish_reason == "length":
            text, finish_reason, usage = self._continue_without_thinking(
                prompt, text, usage, policy,
            )

        return CompletionResponse(
            text=text,
            additional_kwargs={
                "finish_reason": finish_reason,
                "usage": usage,
                "provider": self.provider,
            },
        )

    @llm_completion_callback()
    def stream_complete(
        self,
        prompt: str,
        formatted: bool = False,
        **kwargs: Any,
    ) -> Generator[CompletionResponse, None, None]:
        # Un solo pezzo: compatibile con LlamaIndex, resta la modalità non-streaming.
        response = self.complete(prompt, formatted=formatted, **kwargs)
        yield CompletionResponse(
            text=response.text,
            delta=response.text,
            additional_kwargs=response.additional_kwargs,
        )


class OpenRouterEmbedding(BaseEmbedding):
    """Embedding via OpenRouter, una riga ``call/1`` per richiesta HTTP (ruolo ``embedding``).

    Ogni vettore deve avere ``dimensions`` componenti (``qdrant.embedding_dimension``): non si
    chiede nella richiesta, dove non tutti i modelli lo accettano, si controlla la risposta. Un
    guasto, una risposta malformata o vettori sbagliati danno sempre ``EmbeddingError``: da qui
    non esce mai un errore non tipizzato per la risposta.
    """

    api_base: str = OPENROUTER_API_BASE
    api_key: str = Field(exclude=True, repr=False)
    dimensions: int = 3072
    timeout: float = 120.0
    max_retries: int = 2
    base_delay: float = 2.0
    max_delay: float = 60.0
    patience: float = 0.0
    _client: Any = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        self._client = openai.OpenAI(
            api_key=self.api_key, base_url=self.api_base, timeout=self.timeout, max_retries=0
        )

    @classmethod
    def class_name(cls) -> str:
        return "OpenRouterEmbedding"

    def _build_request(self, texts: list[str]) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "input": texts,
            "encoding_format": "float",
            "extra_body": {"provider": {"data_collection": "deny"}},
        }

    def _vectors(self, response: Any, count: int) -> list[list[float]]:
        """I vettori di una risposta, controllati.

        Risposta malformata (corpo non JSON, campi mancanti, vettore che non è una lista,
        componenti non numeriche o non finite, o tutte nulle): ``BadResponse``, transitoria; senza
        vettori: ``EmptyResponse``. Numero di vettori o dimensione sbagliati: ``EmbeddingError``.
        L'ordine è quello che dice ``index``, se c'è: un vettore non va mai a un altro testo.
        """
        try:
            items = list(response.data or [])
            raw = [item.embedding for item in items]
        except _MALFORMED as exc:
            raise BadResponse(f"risposta di embedding malformata ({type(exc).__name__})") from exc
        if not raw:
            raise EmptyResponse("risposta di embedding senza vettori")
        if len(raw) != count:
            raise EmbeddingError(
                f"Embedding {self.model_name}: {len(raw)} vettori per {count} testi."
            )
        places = [getattr(item, "index", None) for item in items]
        if places != [None] * count:
            if any(position not in places for position in range(count)):
                raise BadResponse("risposta di embedding malformata (indici dei testi)")
            raw = [raw[places.index(position)] for position in range(count)]
        vectors: list[list[float]] = []
        for values in raw:
            if not isinstance(values, (list, tuple)):
                raise BadResponse("risposta di embedding malformata (vettore non lista)")
            if len(values) != self.dimensions:
                raise EmbeddingError(
                    f"Embedding {self.model_name}: vettore di dimensione {len(values)}, la "
                    f"config chiede {self.dimensions} (qdrant.embedding_dimension)."
                )
            if not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                for v in values
            ):
                raise BadResponse("risposta di embedding malformata (componenti non numeriche)")
            if not any(values):
                raise BadResponse("risposta di embedding malformata (vettore nullo)")
            vectors.append([float(v) for v in values])
        return vectors

    def _embed_once(self, texts: list[str], attempt: int) -> list[list[float]]:
        """Una richiesta HTTP e la sua riga ``call/1``; vettori controllati (``_vectors``)."""
        request = self._build_request(texts)
        # Tetto di spesa: prenotazione prima della richiesta (BudgetExhausted: non parte).
        reservation = cost_meter.reserve(kind="embedding", model=self.model_name,
                                         api_base=self.api_base, texts=request["input"],
                                         max_tokens=0)
        started = time.monotonic()
        response = None
        record = {"kind": "embedding", "role": "embedding", "model_requested": self.model_name,
                  "started": started, "attempts": attempt}
        try:
            response = self._client.embeddings.create(**request)
            vectors = self._vectors(response, len(texts))
        except BaseException as exc:
            _close(reservation, response, error=exc)
            call_log.record_call(response=response, error=exc, **record)
            raise
        _close(reservation, response)
        call_log.record_call(response=response, **record)
        return vectors

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Vettori dei testi, con i tentativi sui guasti transitori; poi ``EmbeddingError``."""
        where = f"embedding, modello {self.model_name}"
        again = _Retries(self.max_retries, self.base_delay, self.max_delay, self.patience)
        while True:
            try:
                return self._embed_once(texts, again.made)
            except _EXAMINED + (BadResponse,) as exc:
                if not _is_transient(exc):
                    raise EmbeddingError(
                        f"OpenRouter ha rifiutato la richiesta ({where}): "
                        f"{_describe(exc, self.api_key)}"
                    ) from exc
                if not again.wait(exc, where):
                    raise EmbeddingError(
                        f"OpenRouter non disponibile dopo {_attempts(again.made)} ({where}): "
                        f"{_describe(exc, self.api_key)}"
                    ) from exc

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed([query])[0]

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed([text])[0]

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)
