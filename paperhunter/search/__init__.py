"""``paperhunter search``: trova i paper di un survey, tiene quelli che lo riguardano e li scarica.

- ``where``: in quale corpus, e in quale sua cartella; si decide prima di aprire il run
- ``queries``: che cosa cercare, proposto da un modello e rivisto da chi cerca
- ``sources``: le fonti (arXiv, OpenAlex, Semantic Scholar, Hugging Face)
- ``screening``: quali paper tenere, da titolo e abstract
- ``download``: i PDF
- ``checkpoint``: la ricerca su disco, da cui si riprende
- ``command``: tutti i passi, in ordine
- ``dialog`` e ``answers``: come si chiede a una persona, e come si legge un modello
"""
