"""Test di sessione: l'albero della repo deve essere uguale prima e dopo la suite.

Il nome `test_zz_*` lo fa girare per ultimo (ordine alfabetico dei file).
"""
from conftest import snapshot_tree


def test_repo_tree_unchanged(request):
    before = request.config._repo_snapshot_before
    after = snapshot_tree()
    created = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    modified = sorted(p for p in before.keys() & after.keys() if before[p] != after[p])
    assert not (created or removed or modified), (
        f"albero della repo cambiato: creati={created} rimossi={removed} modificati={modified}"
    )
