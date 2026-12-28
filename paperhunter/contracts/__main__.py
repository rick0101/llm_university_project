"""``python -m paperhunter.contracts [--check | --write | --rebase-generator]``.

Ingresso di sviluppo del registro degli schemi; vedi ``paperhunter.contracts.registry.main``.
"""

from paperhunter.contracts.registry import main

if __name__ == "__main__":
    raise SystemExit(main())
