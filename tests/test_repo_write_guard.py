"""Guardia di scrittura del conftest: nessun test può scrivere dentro la repo.

Un test aveva sovrascritto un indice vero, perché il codice ignorava il percorso della config: da
allora la scrittura è bloccata prima che avvenga.
"""
import os
import stat
import subprocess
import uuid

import pytest
from conftest import PROJECT_ROOT, RepoWriteBlockedError, _repo_write_guard


def _probe_path():
    # nome unico in una cartella che esiste già: se la guardia fallisse, il file va tolto
    return PROJECT_ROOT / "tests" / f"_guard_probe_{uuid.uuid4().hex}.tmp"


def _cleanup(path):
    # solo se la guardia non ha funzionato; in un sottoprocesso, che non eredita l'hook, così la
    # pulizia riesce anche se la guardia si è rotta solo in parte
    if os.path.lexists(path):
        subprocess.run(["rm", "-f", "--", str(path)], check=False)


def test_open_for_writing_inside_repo_is_blocked():
    target = _probe_path()
    try:
        with pytest.raises(RepoWriteBlockedError):
            with open(target, "wb") as f:
                f.write(b"x")
        assert not target.exists()
    finally:
        _cleanup(target)


def test_os_open_with_create_flag_inside_repo_is_blocked():
    target = _probe_path()
    try:
        with pytest.raises(RepoWriteBlockedError):
            os.open(target, os.O_WRONLY | os.O_CREAT, 0o600)
        assert not target.exists()
    finally:
        _cleanup(target)


def test_relative_path_from_repo_cwd_is_blocked(monkeypatch):
    monkeypatch.chdir(PROJECT_ROOT)
    rel = os.path.join("tests", f"_guard_probe_{uuid.uuid4().hex}.tmp")
    try:
        with pytest.raises(RepoWriteBlockedError):
            open(rel, "ab")
        assert not (PROJECT_ROOT / rel).exists()
    finally:
        _cleanup(PROJECT_ROOT / rel)


def test_reading_inside_repo_is_allowed():
    with open(PROJECT_ROOT / "pyproject.toml", "rb") as f:
        assert f.read(1)


def test_writing_in_tmp_path_is_allowed(tmp_path):
    target = tmp_path / "ok.txt"
    target.write_text("ok")
    os.replace(target, tmp_path / "ok2.txt")
    assert (tmp_path / "ok2.txt").read_text() == "ok"


# --- Casi trovati dalla revisione (Opus): percorsi relativi con dir_fd di default, link, maiuscole ---
# Ogni prova usa un nome che non esiste: se la guardia fallisse, il sistema darebbe un altro errore
# (o creerebbe solo il file sonda, tolto nel finally), mai un danno a file veri.


def _rel_probe(suffix=".tmp"):
    return os.path.join("tests", f"_guard_probe_{uuid.uuid4().hex}{suffix}")


def test_relative_remove_is_blocked(monkeypatch):
    monkeypatch.chdir(PROJECT_ROOT)
    with pytest.raises(RepoWriteBlockedError):
        os.remove(_rel_probe())


def test_relative_replace_into_repo_is_blocked(tmp_path, monkeypatch):
    monkeypatch.chdir(PROJECT_ROOT)
    src = tmp_path / "src.txt"
    src.write_text("x")
    rel = _rel_probe()
    try:
        with pytest.raises(RepoWriteBlockedError):
            os.replace(src, rel)
        assert not (PROJECT_ROOT / rel).exists()
    finally:
        _cleanup(PROJECT_ROOT / rel)


def test_relative_mkdir_is_blocked(monkeypatch):
    monkeypatch.chdir(PROJECT_ROOT)
    rel = _rel_probe(suffix="_dir")
    try:
        with pytest.raises(RepoWriteBlockedError):
            os.mkdir(rel)
        from pathlib import Path

        with pytest.raises(RepoWriteBlockedError):
            Path(rel).mkdir()
    finally:
        if (PROJECT_ROOT / rel).is_dir():
            subprocess.run(["rmdir", "--", str(PROJECT_ROOT / rel)], check=False)


def test_relative_utime_is_blocked(monkeypatch):
    monkeypatch.chdir(PROJECT_ROOT)
    with pytest.raises(RepoWriteBlockedError):
        os.utime(_rel_probe())


def test_hard_link_to_repo_file_is_blocked(tmp_path):
    link = tmp_path / "link"
    with pytest.raises(RepoWriteBlockedError):
        os.link(PROJECT_ROOT / "pyproject.toml", link)
    assert not link.exists()


def test_write_through_symlink_into_repo_is_blocked(tmp_path):
    target = _probe_path()
    link = tmp_path / "link"
    os.symlink(target, link)  # il link sta in tmp: ammesso
    try:
        with pytest.raises(RepoWriteBlockedError):
            open(link, "wb")
        assert not target.exists()
    finally:
        _cleanup(target)


def test_case_variant_of_repo_path_is_blocked():
    target = _probe_path()
    variant = str(target).swapcase()
    try:
        with pytest.raises(RepoWriteBlockedError):
            open(variant, "wb")
        assert not target.exists()
    finally:
        _cleanup(target)


def test_rmtree_inside_tmp_is_allowed(tmp_path, monkeypatch):
    import shutil

    monkeypatch.chdir(PROJECT_ROOT)  # rmtree usa percorsi relativi a un dir_fd: non alla cwd

    d = tmp_path / "a" / "b"
    d.mkdir(parents=True)
    (d / "f.txt").write_text("x")
    shutil.rmtree(tmp_path / "a")
    assert not (tmp_path / "a").exists()


# --- Seconda revisione (Opus): link della repo, dir_fd, descrittori, sqlite, chflags, socket ---
# Dove l'operazione vera potrebbe toccare file veri della repo si chiama l'hook direttamente: decide
# senza eseguire nulla. Le operazioni vere usano nomi inesistenti o rimettono gli stessi valori.


def test_symlink_entry_inside_repo_is_blocked_even_if_it_points_outside(tmp_path):
    bindir = PROJECT_ROOT / "venv" / "bin"
    links = [p for p in sorted(bindir.glob("python*")) if p.is_symlink()
             and not os.path.realpath(p).startswith(str(PROJECT_ROOT) + os.sep)]
    if not links:
        pytest.skip("nessun link della repo che punti fuori")
    link = str(links[0])
    with pytest.raises(RepoWriteBlockedError):
        _repo_write_guard("os.remove", (link, -1))
    with pytest.raises(RepoWriteBlockedError):
        _repo_write_guard("os.rename", (link, str(tmp_path / "x"), -1, -1))


def test_symlink_in_tmp_pointing_into_repo_can_be_renamed_and_removed(tmp_path):
    link = tmp_path / "to_repo"
    os.symlink(PROJECT_ROOT / "pyproject.toml", link)
    os.rename(link, tmp_path / "to_repo2")
    os.remove(tmp_path / "to_repo2")  # toglie il link, non il file a cui punta
    assert (PROJECT_ROOT / "pyproject.toml").is_file()


@pytest.mark.skipif(os.unlink not in os.supports_dir_fd, reason="dir_fd non supportato")
def test_dir_fd_opened_on_repo_folder_is_resolved(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # cwd fuori dalla repo: conta solo il dir_fd
    fd = os.open(PROJECT_ROOT / "tests", os.O_RDONLY)  # apertura in lettura: ammessa
    try:
        with pytest.raises(RepoWriteBlockedError):
            os.remove(f"_guard_probe_{uuid.uuid4().hex}.tmp", dir_fd=fd)  # nome inesistente
    finally:
        os.close(fd)


@pytest.mark.skipif(os.unlink not in os.supports_dir_fd, reason="dir_fd non supportato")
def test_dir_fd_opened_on_tmp_is_allowed_with_repo_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(PROJECT_ROOT)
    (tmp_path / "z.txt").write_text("x")
    fd = os.open(tmp_path, os.O_RDONLY)
    try:
        os.remove("z.txt", dir_fd=fd)
    finally:
        os.close(fd)
    assert not (tmp_path / "z.txt").exists()


def test_descriptor_of_repo_file_is_checked(tmp_path):
    path = PROJECT_ROOT / "pyproject.toml"
    st = os.stat(path)
    fd = os.open(path, os.O_RDONLY)  # in lettura: ammesso
    try:
        # operazioni vere con gli stessi valori: se la guardia fallisse il file non cambierebbe
        with pytest.raises(RepoWriteBlockedError):
            os.fchmod(fd, stat.S_IMODE(st.st_mode))
        with pytest.raises(RepoWriteBlockedError):
            os.utime(fd, ns=(st.st_atime_ns, st.st_mtime_ns))
        for event, args in [("os.truncate", (fd, 0)), ("os.chown", (fd, -1, -1, -1))]:
            with pytest.raises(RepoWriteBlockedError):
                _repo_write_guard(event, args)
    finally:
        os.close(fd)
    other = tmp_path / "f.txt"
    other.write_text("x")
    fd = os.open(other, os.O_RDWR)
    try:
        os.ftruncate(fd, 0)  # descrittore di un file in tmp: ammesso
    finally:
        os.close(fd)


def test_sqlite_uri_variants(tmp_path):
    probe = str(_probe_path())
    for db in (probe, f"file:{probe}", f"file://localhost{probe}",
               "file:" + probe.replace("_", "%5F")):
        with pytest.raises(RepoWriteBlockedError):
            _repo_write_guard("sqlite3.connect", (db,))
    ro = f"file:{PROJECT_ROOT / 'pyproject.toml'}?mode=ro"
    for db in ("", ":memory:", "file::memory:?cache=shared", ro, str(tmp_path / "x.db")):
        _repo_write_guard("sqlite3.connect", (db,))  # ammessi


@pytest.mark.skipif(not hasattr(os, "chflags"), reason="chflags non disponibile")
def test_chflags_is_blocked():
    with pytest.raises(RepoWriteBlockedError):
        os.chflags(_probe_path(), 0)  # nome inesistente


def test_unix_socket_bind_inside_repo_is_blocked(monkeypatch):
    import socket

    monkeypatch.chdir(PROJECT_ROOT)  # percorso relativo: i socket Unix hanno un limite di lunghezza
    rel = os.path.join("tests", f"_gp_{uuid.uuid4().hex[:8]}.sock")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        with pytest.raises(RepoWriteBlockedError):
            sock.bind(rel)
        assert not os.path.lexists(PROJECT_ROOT / rel)
    finally:
        sock.close()
        _cleanup(PROJECT_ROOT / rel)
    _repo_write_guard("socket.bind", (None, ("127.0.0.1", 0)))  # indirizzo di rete: ignorato
