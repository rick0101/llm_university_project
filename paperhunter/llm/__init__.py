"""Client OpenRouter unico per chat ed embedding, con i modelli scelti per ruolo.

- ``roles``: ruoli noti e modello di ciascuno dalla config (modulo foglia, senza dipendenze
  pesanti: lo importa anche ``paperhunter.config``);
- ``client``: ``OpenRouterChat`` (LlamaIndex ``CustomLLM``) e ``OpenRouterEmbedding``, con i
  tentativi e la mappa degli errori;
- ``cost_meter``: tetto di spesa del comando nel run, prenotato prima di ogni
  richiesta a pagamento al prezzo più alto tra listino pubblico di OpenRouter, fasce e provider
  del modello (``BudgetExhausted``, exit 5).

La pipeline non li costruisce da sé: passa da ``paperhunter.utils.llm_factory``.
"""
