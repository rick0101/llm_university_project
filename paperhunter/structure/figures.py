"""I disegni del survey, fatti dal codice coi numeri del corpus: nessun modello, nessun dato nuovo.

Qui c'è solo come si disegna; che cosa ci va, e le didascalie, li mette ``methodology``. Ogni figura
esce due volte: ``.svg``, che si vede nel Markdown, e ``.pdf``, che usa il LaTeX. Nell'SVG i
caratteri sono tracciati, così è uguale dovunque.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple, Optional

import pymupdf

from paperhunter.utils.files import write_atomic

FOLDER = "figures"
WIDTH = 460.0  # punti: una colonna di testo su A4
_INK, _SOFT, _LINE = "#191919", "#666666", "#b3b3b3"
# I primi due colori della tavolozza, distinti anche per chi non vede bene i colori.
_FIRST, _SECOND = "#257de0", "#f47230"
_WASH = "#eef4fc"
_THICK, _GAP, _ROUND = 24.0, 1.5, 3.0


class Step(NamedTuple):
    label: str
    number: int
    notes: Sequence[str] = ()  # accanto al riquadro, una riga l'una


class Column(NamedTuple):
    label: str
    group: str  # sotto le etichette, una volta per gruppo
    first: int
    second: int


class Row(NamedTuple):
    label: str
    number: Optional[int]  # None: solo un titolo
    inside: bool  # sotto il titolo di prima


def flow(steps: Sequence[Step], into: Path) -> None:
    """Riquadri in fila dall'alto, col numero; accanto, che cosa entra o resta fuori."""
    wide, left, size = 215.0, 240.0, 8.0
    sheet = _Sheet()
    notes = [[line for note in step.notes for line in _wrap(note, WIDTH - left, size)]
             for step in steps]
    top = 1.0
    for n, (step, beside) in enumerate(zip(steps, notes)):
        label = _wrap(step.label, wide - 70, 9)
        high = 12.0 + 12 * len(label)
        room = max(high, 11.0 * len(beside) + 2)
        box = top + (room - high) / 2
        if n:
            sheet.line(wide / 2, before, wide / 2, box, arrow=True)
        sheet.box(0.5, box, wide, box + high)
        for k, line in enumerate(label):
            sheet.text(8, box + 15 + 12 * k, line, 9)
        sheet.text(wide - 8, box + high / 2 + 4, f"{step.number:,}", 11, bold=True, right=True)
        if beside:
            sheet.line(wide, box + high / 2, left - 6, box + high / 2)
            start = box + high / 2 - 11 * len(beside) / 2 + 8.5
            for k, line in enumerate(beside):
                sheet.text(left, start + 11 * k, line, size, _SOFT)
        before, top = box + high, top + room + 18
    sheet.save(into, top - 17)


def columns(bars: Sequence[Column], names: tuple[str, str], into: Path) -> None:
    """Colonne in due parti, una sull'altra, col totale in cima."""
    sheet, base, high = _Sheet(), 178.0, 130.0
    slot = WIDTH / len(bars)
    thick = min(_THICK, slot - 4)
    most = max(bar.first + bar.second for bar in bars)
    x = 0.0
    for name, color in zip(names, (_FIRST, _SECOND)):
        sheet.fill(x, 4, x + 9, 13, color)
        sheet.text(x + 13, 12, name, 8, _SOFT)
        x += 13 + _width(name, 8) + 18
    for n, bar in enumerate(bars):
        middle, y = slot * (n + 0.5), base
        parts = [(bar.first, _FIRST), (bar.second, _SECOND)]
        last = max((k for k, (number, _) in enumerate(parts) if number), default=None)
        for k, (number, color) in enumerate(parts):
            if not number:
                continue
            tall = high * number / most
            sheet.fill(middle - thick / 2, y - tall, middle + thick / 2, y, color, k == last)
            y -= tall + _GAP
        total = bar.first + bar.second
        sheet.text(middle, (y + _GAP if total else base) - 4, f"{total:,}", 8, center=True)
        sheet.text(middle, base + 12, bar.label, 8, _SOFT, center=True)
    sheet.line(0, base, WIDTH, base)
    start = 0
    for n, bar in enumerate(bars):
        if n + 1 == len(bars) or bars[n + 1].group != bar.group:
            if bar.group:
                sheet.line(slot * start + 3, base + 18, slot * (n + 1) - 3, base + 18)
                sheet.text(slot * (start + n + 1) / 2, base + 29, bar.group, 8, _INK, center=True)
            start = n + 1
    sheet.save(into, base + (34 if any(bar.group for bar in bars) else 17))


def tree(rows: Sequence[Row], into: Path) -> None:
    """I titoli, uno per riga, con una barra lunga quanto il numero."""
    sheet, left, inner = _Sheet(), 300.0, 14.0
    most = max((row.number or 0 for row in rows), default=0) or 1
    longest = WIDTH - left - 24
    y = 2.0
    for n, row in enumerate(rows):
        y += 7 * (n > 0 and not row.inside)
        x, size = inner * row.inside, 8.0
        lines = _wrap(row.label, left - x - 8, size, bold=not row.inside)
        for k, line in enumerate(lines):
            sheet.text(x, y + 9 + 10 * k, line, size, bold=not row.inside)
        if row.number:
            wide = max(2.0, longest * row.number / most)
            sheet.fill(left, y + 2, left + wide, y + 10, _FIRST)
            sheet.text(left + wide + 4, y + 9, f"{row.number:,}", size)
        y += 10 * len(lines) + 3
    sheet.save(into, y + 1)


class _Sheet:
    """Una pagina larga ``WIDTH``: si disegna, e solo alla fine si sa quanto è alta."""

    def __init__(self) -> None:
        self._marks: list[tuple] = []
        self._words: list[tuple] = []

    def box(self, x0: float, y0: float, x1: float, y1: float) -> None:
        self._marks.append(("box", x0, y0, x1, y1))

    def fill(self, x0: float, y0: float, x1: float, y1: float, color: str,
             rounded: bool = False) -> None:
        self._marks.append(("fill", x0, y0, x1, y1, color, rounded))

    def line(self, x0: float, y0: float, x1: float, y1: float, arrow: bool = False) -> None:
        self._marks.append(("line", x0, y0, x1, y1, arrow))

    def text(self, x: float, y: float, words: str, size: float, color: str = _INK, *,
             bold: bool = False, right: bool = False, center: bool = False) -> None:
        wide = _width(words, size, bold) if right or center else 0
        self._words.append((x - wide * (1 if right else 0.5), y, words, size, color, bold))

    def save(self, into: Path, height: float) -> None:
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=WIDTH, height=height)
            shape = page.new_shape()
            shape.draw_rect(page.rect)
            shape.finish(color=None, fill=(1, 1, 1))
            for kind, x0, y0, x1, y1, *more in self._marks:
                if kind == "box":
                    shape.draw_rect((x0, y0, x1, y1), radius=min(1, 4 / min(x1 - x0, y1 - y0)))
                    shape.finish(color=_rgb(_FIRST), fill=_rgb(_WASH), width=0.8)
                elif kind == "fill":
                    color, rounded = more
                    if rounded and y1 - y0 > 2 * _ROUND:  # tonda in cima, dritta alla base
                        shape.draw_rect((x0, y0, x1, y1),
                                        radius=_ROUND / min(x1 - x0, y1 - y0))
                        shape.finish(color=None, fill=_rgb(color))
                        y0 += _ROUND
                    shape.draw_rect((x0, y0, x1, y1))
                    shape.finish(color=None, fill=_rgb(color))
                else:
                    shape.draw_line((x0, y0), (x1, y1))
                    shape.finish(color=_rgb(_LINE), width=0.8)
                    if more[0]:
                        shape.draw_polyline([(x1 - 3, y1 - 5), (x1 + 3, y1 - 5), (x1, y1)])
                        shape.finish(color=None, fill=_rgb(_LINE), closePath=True)
            shape.commit()
            for x, y, words, size, color, bold in self._words:
                writer = pymupdf.TextWriter(page.rect, color=_rgb(color))
                writer.append((x, y), words, font=_font(bold), fontsize=size)
                writer.write_text(page)
            svg = page.get_svg_image(text_as_path=True)
            pdf.subset_fonts()
            content = pdf.tobytes(garbage=3, deflate=True, no_new_id=True)
        write_atomic(into.with_suffix(".svg"), svg.encode("utf-8"))
        write_atomic(into.with_suffix(".pdf"), content)


_FONTS: dict[bool, pymupdf.Font] = {}


def _font(bold: bool) -> pymupdf.Font:
    if bold not in _FONTS:
        _FONTS[bold] = pymupdf.Font("hebo" if bold else "helv")
    return _FONTS[bold]


def _width(words: str, size: float, bold: bool = False) -> float:
    return _font(bold).text_length(words, fontsize=size)


def _wrap(words: str, wide: float, size: float, bold: bool = False) -> list[str]:
    """Le righe che stanno in ``wide``; una parola più lunga si spezza."""
    lines, line = [], ""
    for word in words.split():
        if line and _width(f"{line} {word}", size, bold) > wide:
            lines.append(line)
            line = ""
        line = f"{line} {word}".strip()
        while _width(line, size, bold) > wide and len(line) > 1:
            fits = next((n for n in range(len(line) - 1, 1, -1)
                         if _width(line[:n], size, bold) <= wide), 1)
            lines.append(line[:fits])
            line = line[fits:]
    return [*lines, line] if line or not lines else lines


def _rgb(color: str) -> tuple[float, ...]:
    return tuple(int(color[n:n + 2], 16) / 255 for n in (1, 3, 5))
