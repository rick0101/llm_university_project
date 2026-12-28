"""Schede dei paper (``card/2``): che cosa un lavoro porta di suo, con quali risultati e limiti,
ognuno legato alle frasi che lo dicono.

- ``validators``: il testo che si dà al modello (``Paper``) e le regole che una scheda deve
  rispettare, senza LLM;
- ``view``: la scheda compatta e il testo da mettere in un prompt;
- ``builder``: il prompt, la scheda dalla risposta, i ritentativi, i file in ``cards.dir``;
- ``upgrade``: le schede di prima, lette nella forma di adesso.
"""
