# Copyright (c) 2026 TofuShawn
# SPDX-License-Identifier: GPL-3.0-or-later

"""BoardWidget — the self-painted Normal / Ultimate board.

Split out of ui.qtui (H2). Paint-time colours and the animation switch are
read from the live ``qtui`` module (D47): tests and set_theme rebind
``qtui.PAL`` / monkeypatch ``qtui.anim_enabled`` and every paint here must
follow without a snapshot.
"""

import math

from PySide6.QtCore import QEasingCurve, QPointF, QRectF, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from az.rustbridge import RustUltimateGame
from core.game import EMPTY, O, X, NormalGame, micro_win_line
from ui import qtui

# Sealed macro-chunk states that get a flat mask over their cells: X won,
# O won, "D" drawn (full with no winner). Clicking any of them reveals.
_MACRO_SEALED = (X, O, "D")

# Precomputed unit octagon vertices for the O emblem (avoids 8x trig per mark per frame).
_OCT_UNIT = tuple(
    (math.cos(math.radians(22.5 + 45.0 * k)), math.sin(math.radians(22.5 + 45.0 * k)))
    for k in range(8)
)

_COLOR_CACHE: dict[str, QColor] = {}


def _qcolor(spec) -> QColor:
    """Cached immutable QColor lookup for palette hex/rgba strings."""
    if isinstance(spec, str):
        c = _COLOR_CACHE.get(spec)
        if c is None:
            c = QColor(spec)
            _COLOR_CACHE[spec] = c
        return c
    return QColor(spec)


class BoardWidget(QWidget):
    cell_clicked = Signal(object)
    reveal_changed = Signal()

    MARGIN = 14.0
    GAP = 3.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.game = None
        self.legal = set()
        self.legal_order = []
        self.cursor = None  # keyboard cursor: a legal move (int or (m, i))
        self.highlight = None  # persistent best-move highlight (set by 1-9 / list click)
        self.flash_cell = None
        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self._clear_flash)
        # Reveal a sealed chunk (X win / O win / drawn) by clicking it; any
        # number can stay open at once. `_revealed` is the open set and
        # `_reveal_mix` holds only in-flight fade blends.
        self._revealed = set()
        self._reveal_mix = {}
        self._reveal_anims = {}
        # mask fade-in: a newly won chunk eases its mask in instead of
        # popping (history jumps / new games set every blend to 1.0)
        self._mask_blend = {}
        self._mask_anims = {}
        self._won_cache = set()
        # AZNet policy heat {(m, i): p} over the empty cells; cleared on
        # every position change, re-applied by a fresh analysis
        self._heat = {}
        # stone "stamp" press + progressive win-line draw
        self._stamp_cell = None
        self._stamp_t = 1.0
        self._stamp_anim = QVariantAnimation(self)
        self._stamp_anim.setDuration(170)
        self._stamp_anim.setEasingCurve(QEasingCurve.OutCubic)
        self._stamp_anim.setStartValue(0.0)
        self._stamp_anim.setEndValue(1.0)
        self._stamp_anim.valueChanged.connect(self._on_stamp_anim)
        self._stamp_anim.finished.connect(self._on_stamp_done)
        self._win_t = 1.0
        self._win_anim = QVariantAnimation(self)
        self._win_anim.setDuration(260)
        self._win_anim.setEasingCurve(QEasingCurve.OutCubic)
        self._win_anim.setStartValue(0.0)
        self._win_anim.setEndValue(1.0)
        self._win_anim.valueChanged.connect(self._on_win_anim)
        self.setMinimumSize(300, 300)

    def _cell_dirty_rect(self, move, pad=6.0):
        if self.game is None or not self._valid_cell(move):
            return None
        _, cell, ox, oy = self._grid()
        row, col = self._grid_cell(move)
        # Stamp scales up to 1.25x, so expand dirty rect around the cell.
        extra = max(pad, cell * 0.2)
        return (
            self._cell_rect(row, col, cell, ox, oy)
            .adjusted(-extra, -extra, extra, extra)
            .toAlignedRect()
        )

    def _macro_dirty_rect(self, m, pad=6.0):
        if self.game is None or not isinstance(self.game, RustUltimateGame):
            return None
        _, cell, ox, oy = self._grid()
        return self._macro_rect(m, cell, ox, oy).adjusted(-pad, -pad, pad, pad).toAlignedRect()

    def _on_stamp_anim(self, v):
        self._stamp_t = float(v)
        r = self._cell_dirty_rect(self._stamp_cell)
        if r is not None:
            self.update(r)
        else:
            self.update()

    def _on_stamp_done(self):
        prev = self._stamp_cell
        self._stamp_cell = None
        self._stamp_t = 1.0
        r = self._cell_dirty_rect(prev)
        if r is not None:
            self.update(r)
        else:
            self.update()

    def animate_move(self, move):
        """Stamp-press animation for a freshly placed stone; skipped
        entirely when Reduce Motion is on."""
        if not qtui.anim_enabled():
            return
        self._stamp_anim.stop()
        self._stamp_cell = move
        self._stamp_t = 0.0
        self._stamp_anim.start()

    def animate_win_line(self):
        """Progressive draw-in of the game-ending strike line."""
        if not qtui.anim_enabled():
            self._win_t = 1.0
            self.update()
            return
        self._win_anim.stop()
        self._win_t = 0.0
        self._win_anim.start()

    def _on_win_anim(self, v):
        self._win_t = float(v)
        self.update()

    def set_policy_heat(self, priors):
        """AZNet policy priors over the legal moves, painted as a tint
        on the empty cells (None/{} clears). Pure display state — neither
        the rules nor the engines read it."""
        self._heat = dict(priors) if priors else {}
        self.update()

    def set_game(self, game):
        prev_won = self._won_cache
        self.game = game
        self.legal_order = list(game.legal_moves())
        self.legal = set(self.legal_order)
        if self.cursor is not None and not self._valid_cell(self.cursor):
            self.cursor = None
        self.highlight = None
        self.flash_cell = None
        self._stamp_cell = None  # a new position invalidates a running stamp
        self._stamp_anim.stop()
        self._heat = {}  # stale priors never outlive their position
        if isinstance(game, RustUltimateGame):
            won = {m for m in range(9) if game.macro[m] in _MACRO_SEALED}
            for m in list(self._mask_anims):
                if m not in won:
                    self._finish_mask(m)
            fresh = won - prev_won
            if len(fresh) == 1:
                # natural progression: exactly one chunk flipped — fade it in
                for m in won:
                    self._finish_mask(m)
                self._start_mask_fade(next(iter(fresh)))
            else:
                # history jump / new game: every mask appears instantly
                for m in won:
                    self._finish_mask(m)
            self._won_cache = won
        else:
            for m in list(self._mask_anims):
                self._finish_mask(m)
            for anim in self._reveal_anims.values():
                anim.stop()
            self._reveal_anims.clear()
            self._reveal_mix.clear()
            self._revealed.clear()
            self._win_anim.stop()
            self._won_cache = set()
        self.update()

    def _start_mask_fade(self, m):
        if not qtui.anim_enabled():
            self._mask_blend[m] = 1.0
            return
        anim = self._mask_anims.get(m)
        if anim is None:
            anim = QVariantAnimation(self)
            anim.setDuration(240)
            anim.setEasingCurve(QEasingCurve.OutCubic)
            anim.valueChanged.connect(lambda v, mm=m: self._on_mask_anim(mm, v))
            self._mask_anims[m] = anim
        self._mask_blend[m] = 0.0
        anim.stop()
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.start()

    def _on_mask_anim(self, m, v):
        self._mask_blend[m] = float(v)
        r = self._macro_dirty_rect(m)
        if r is not None:
            self.update(r)
        else:
            self.update()

    def _finish_mask(self, m):
        anim = self._mask_anims.pop(m, None)
        if anim is not None:
            anim.stop()
            anim.deleteLater()
        self._mask_blend[m] = 1.0

    def sealed_macros(self):
        """Chunk indices currently sealed: X/O wins and full-board draws."""
        if not isinstance(self.game, RustUltimateGame):
            return set()
        return {m for m in range(9) if self.game.macro[m] in _MACRO_SEALED}

    def revealed_macros(self):
        """Chunk indices whose cells are shown through their mask."""
        return set(self._revealed)

    def reset_reveal(self):
        """Mask every revealed chunk again (new game / fresh move)."""
        for anim in self._reveal_anims.values():
            anim.stop()
            anim.deleteLater()
        self._reveal_anims.clear()
        self._reveal_mix.clear()
        self._revealed.clear()
        self.reveal_changed.emit()
        self.update()

    def _reveal_blend(self, m):
        if m in self._reveal_mix:
            return self._reveal_mix[m]
        return 1.0 if m in self._revealed else 0.0

    def _on_reveal_anim(self, m, value):
        self._reveal_mix[m] = float(value)
        r = self._macro_dirty_rect(m)
        if r is not None:
            self.update(r)
        else:
            self.update()

    def _finish_reveal_anim(self, m):
        anim = self._reveal_anims.pop(m, None)
        if anim is not None:
            anim.deleteLater()
        self._reveal_mix.pop(m, None)
        r = self._macro_dirty_rect(m)
        if r is not None:
            self.update(r)
        else:
            self.update()

    def _animate_reveal(self, m):
        target = 1.0 if m in self._revealed else 0.0
        cur = self._reveal_blend(m)
        old = self._reveal_anims.pop(m, None)
        if old is not None:
            old.stop()
            old.deleteLater()
        if not qtui.anim_enabled() or abs(cur - target) < 1e-9:
            self._reveal_mix.pop(m, None)
            self.update()
            return
        self._reveal_mix[m] = cur
        anim = QVariantAnimation(self)
        anim.setDuration(180)
        anim.setEasingCurve(QEasingCurve.OutCubic)
        anim.setStartValue(cur)
        anim.setEndValue(target)
        anim.valueChanged.connect(lambda v, mm=m: self._on_reveal_anim(mm, v))
        anim.finished.connect(lambda mm=m: self._finish_reveal_anim(mm))
        self._reveal_anims[m] = anim
        anim.start()

    def _toggle_reveal(self, m):
        """Toggle one sealed chunk's mask; the others stay as they are."""
        if m in self._revealed:
            self._revealed.discard(m)
        else:
            self._revealed.add(m)
        self._animate_reveal(m)
        self.reveal_changed.emit()

    def toggle_all_reveals(self):
        """Open every sealed chunk at once, or mask them all when every
        sealed chunk is already open. Returns True when it opened them."""
        sealed = self.sealed_macros()
        if not sealed:
            return False
        opening = not sealed.issubset(self._revealed)
        if opening:
            self._revealed.update(sealed)
        else:
            self._revealed.clear()
        for m in sealed:
            self._animate_reveal(m)
        self.reveal_changed.emit()
        return opening

    def _macro_at(self, px, py):
        if not isinstance(self.game, RustUltimateGame):
            return None
        n, cell, ox, oy = self._grid()
        col = int((px - ox) // (cell + self.GAP))
        row = int((py - oy) // (cell + self.GAP))
        if not (0 <= row < n and 0 <= col < n):
            return None
        return (row // 3) * 3 + (col // 3)

    def flash(self, move):
        self.flash_cell = move
        self.update()
        self._flash_timer.start(900)

    def set_highlight(self, move):
        """Persistent best-move highlight (None clears); cleared by the next
        position change in set_game, so it lasts until the next move."""
        if move is not None and not self._valid_cell(move):
            return
        if self.highlight != move:
            self.highlight = move
            self.update()

    def _clear_flash(self):
        self.flash_cell = None
        self.update()

    def _grid(self):
        n = 9 if isinstance(self.game, RustUltimateGame) else 3
        cell = (min(self.width(), self.height()) - 2 * self.MARGIN - (n - 1) * self.GAP) / n
        grid = n * cell + (n - 1) * self.GAP
        return n, cell, (self.width() - grid) / 2, (self.height() - grid) / 2

    def _cell_rect(self, row, col, cell, ox, oy):
        x = ox + col * (cell + self.GAP)
        y = oy + row * (cell + self.GAP)
        return QRectF(x, y, cell, cell)

    def _macro_rect(self, m, cell, ox, oy):
        """Return the QRectF of the whole 3x3 macro chunk for macro index m."""
        mr, mc = divmod(m, 3)
        x = ox + mc * 3 * (cell + self.GAP)
        y = oy + mr * 3 * (cell + self.GAP)
        size = cell * 3 + 2 * self.GAP
        return QRectF(x, y, size, size)

    def _move_at(self, px, py):
        n, cell, ox, oy = self._grid()
        col = int((px - ox) // (cell + self.GAP))
        row = int((py - oy) // (cell + self.GAP))
        if not (0 <= row < n and 0 <= col < n):
            return None
        if isinstance(self.game, NormalGame):
            return row * 3 + col
        m = (row // 3) * 3 + (col // 3)
        i = (row % 3) * 3 + (col % 3)
        return (m, i)

    def mousePressEvent(self, event):
        if self.game is None:
            return
        if isinstance(self.game, RustUltimateGame):
            m = self._macro_at(event.position().x(), event.position().y())
            if m is not None and self.game.macro[m] in _MACRO_SEALED:
                self._toggle_reveal(m)
                return
        if self.game.is_over():
            return
        move = self._move_at(event.position().x(), event.position().y())
        if move is not None and move in self.legal:
            self.cell_clicked.emit(move)

    # -- keyboard cursor ---------------------------------------------------

    def _valid_cell(self, move):
        """Any cell on the current board grid (occupied cells included)."""
        if self.game is None:
            return False
        if isinstance(self.game, RustUltimateGame):
            return (
                isinstance(move, tuple)
                and len(move) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) for v in move)
                and all(0 <= v < 9 for v in move)
            )
        return isinstance(move, int) and not isinstance(move, bool) and 0 <= move < 9

    def set_cursor(self, move):
        """Set the keyboard cursor (None clears); off-board values are ignored.

        The cursor may rest on an occupied or illegal cell — only playing it
        is refused, so rows of stones never become walls to navigate around.
        """
        if move is not None and not self._valid_cell(move):
            return
        if self.cursor != move:
            self.cursor = move
            self.update()

    def reset_cursor(self, prefer=None):
        """Place the cursor on `prefer` when legal, else the first legal cell
        (or the board's first cell when nothing is playable)."""
        if prefer is not None and prefer in self.legal:
            cursor = prefer
        elif self.legal_order:
            cursor = self.legal_order[0]
        elif self.game is not None:
            cursor = self._cell_move(0, 0)
        else:
            cursor = None
        if self.cursor != cursor:
            self.cursor = cursor
            self.update()

    def cursor_move(self):
        """The legal move under the keyboard cursor, or None when Space would
        be refused (cursor absent, or on an occupied cell / closed chunk)."""
        return self.cursor if self.cursor in self.legal else None

    def _grid_cell(self, move):
        """(row, col) of a cell on the 3x3 (Normal) or 9x9 (Ultimate) grid."""
        if not isinstance(self.game, RustUltimateGame):
            return divmod(move, 3)
        m, i = move
        mr, mc = divmod(m, 3)
        ir, ic = divmod(i, 3)
        return mr * 3 + ir, mc * 3 + ic

    def _cell_move(self, row, col):
        """Inverse of `_grid_cell`: the cell at (row, col) as a game move."""
        if not isinstance(self.game, RustUltimateGame):
            return row * 3 + col
        m = (row // 3) * 3 + (col // 3)
        i = (row % 3) * 3 + (col % 3)
        return m, i

    def move_cursor(self, dr, dc):
        """Step the keyboard cursor one grid cell (3x3 Normal / 9x9 Ultimate).

        Moves over occupied cells too: every on-board cell is walkable, the
        clamped edge simply stops at the border. Play refusal happens when the
        cursor cell is not a legal move, not while navigating."""
        if self.game is None:
            return False
        n = 9 if isinstance(self.game, RustUltimateGame) else 3
        if self._valid_cell(self.cursor):
            cur = self.cursor
        elif self.legal_order:
            cur = self.legal_order[0]
        else:
            cur = self._cell_move(0, 0)
        row, col = self._grid_cell(cur)
        row = max(0, min(n - 1, row + dr))
        col = max(0, min(n - 1, col + dc))
        target = self._cell_move(row, col)
        if self.cursor != target:
            self.cursor = target
            self.update()
        return True

    def _paint_cursor(self, painter, cell, ox, oy):
        """Keyboard cursor cell: solid signal-yellow frame for a legal cell,
        dashed muted frame for an occupied / closed-chunk cell Space refuses."""
        row, col = self._grid_cell(self.cursor)
        rect = self._cell_rect(row, col, cell, ox, oy)
        legal = self.cursor in self.legal
        if legal:
            color = QColor(qtui.PAL["bar_signal"])
            wash = QColor(color)
            wash.setAlpha(60)
            pen = QPen(color, max(2.0, cell * 0.06))
        else:
            color = QColor(qtui.PAL["chart_axis"])
            color.setAlpha(210)
            wash = QColor(color)
            wash.setAlpha(30)
            pen = QPen(color, max(2.0, cell * 0.055))
            pen.setStyle(Qt.DashLine)
            pen.setDashPattern([3.0, 2.0])
        painter.fillRect(rect, wash)
        pen.setJoinStyle(Qt.MiterJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        inset = max(1.5, cell * 0.05)
        painter.drawRect(rect.adjusted(inset, inset, -inset, -inset))

    def _paint_highlight(self, painter, rect):
        """Persistent best-move highlight: light wash + four corner brackets
        (distinct from the cursor frame, readable under it too)."""
        color = QColor(qtui.PAL["flash"])
        wash = QColor(color)
        wash.setAlpha(34)
        painter.fillRect(rect, wash)
        pen = QPen(color, max(2.0, rect.width() * 0.055))
        pen.setCapStyle(Qt.FlatCap)
        pen.setJoinStyle(Qt.MiterJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        inset = max(2.0, rect.width() * 0.05)
        arm = rect.width() * 0.26
        left, top = rect.left() + inset, rect.top() + inset
        right, bottom = rect.right() - inset, rect.bottom() - inset
        corners = (
            (left, top, 1, 1),
            (right, top, -1, 1),
            (left, bottom, 1, -1),
            (right, bottom, -1, -1),
        )
        for cx, cy, dx, dy in corners:
            painter.drawLine(QPointF(cx, cy), QPointF(cx + dx * arm, cy))
            painter.drawLine(QPointF(cx, cy), QPointF(cx, cy + dy * arm))

    def paintEvent(self, event):
        if self.game is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        # Opaque plate sized to the board only (not the whole widget): the
        # backdrop must not bleed through the 3px cell gaps, but the margins
        # around the board stay transparent so the page reads as one canvas.
        n, cell, ox, oy = self._grid()
        span = n * cell + (n - 1) * self.GAP
        plate_rect = QRectF(ox, oy, span, span).adjusted(-8.0, -8.0, 8.0, 8.0)
        painter.fillRect(plate_rect, QColor(qtui.PAL["plate"]))
        painter.setPen(QPen(QColor(qtui.PAL["frame"]), 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(plate_rect.adjusted(0, 0, -1, -1))
        if QColor(qtui.PAL["page_rule"]).alpha() > 0:
            # IKB gallery plate: Klein-blue registration brackets around the
            # board surface so the playfield sits framed on archival paper.
            self._draw_brackets(
                painter,
                plate_rect.adjusted(-3.0, -3.0, 3.0, 3.0),
                QColor(qtui.PAL["active_outline"]),
                width=2.0,
                tick=14.0,
            )
        clip = QRectF(event.rect()).adjusted(-2.0, -2.0, 2.0, 2.0) if event is not None else None
        if isinstance(self.game, RustUltimateGame):
            self._paint_ultimate(painter, clip)
        else:
            self._paint_normal(painter)
        if self._valid_cell(self.cursor):
            self._paint_cursor(painter, cell, ox, oy)

    # -- shared helpers -----------------------------------------------------

    def _paint_cell(self, painter, rect, mark, is_flash, cell_id=None):
        painter.setPen(Qt.NoPen)
        painter.setBrush(_qcolor(qtui.PAL["cell_filled"] if mark else qtui.PAL["cell_empty"]))
        painter.drawRect(rect)
        if mark in (X, O):
            stamping = cell_id is not None and cell_id == self._stamp_cell and self._stamp_t < 1.0
            if stamping:
                # stamp press: settle from 1.25x down onto the cell while
                # fading in — mechanical, sharp, no bounce.
                t = self._stamp_t
                s = 1.25 - 0.25 * t
                painter.save()
                painter.setOpacity(min(1.0, 0.25 + 0.75 * t))
                cx, cy = rect.center().x(), rect.center().y()
                half = rect.width() / 2.0 * s
                srect = QRectF(cx - half, cy - half, half * 2.0, half * 2.0)
                self._paint_mark(painter, srect, mark)
                painter.restore()
            else:
                self._paint_mark(painter, rect, mark)
        if self.highlight is not None and cell_id == self.highlight:
            self._paint_highlight(painter, rect)
        if is_flash:
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(qtui.PAL["flash"]), 3))
            painter.drawRect(rect.adjusted(1, 1, -1, -1))

    def _paint_mark(self, painter, rect, player, color=None):
        color = qtui._mark_color(player) if color is None else QColor(color)
        if player == "D":
            # drawn chunk badge: a hash / 3x3 grid glyph (two vertical and
            # two horizontal strokes) in the same mechanical pen as X/O
            inset = rect.width() * 0.12
            x0, x1 = rect.left() + inset, rect.right() - inset
            y0, y1 = rect.top() + inset, rect.bottom() - inset
            pen = QPen(color, max(2.0, rect.width() * 0.11))
            pen.setCapStyle(Qt.SquareCap)
            pen.setJoinStyle(Qt.MiterJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            for k in (1.0 / 3.0, 2.0 / 3.0):
                x = x0 + (x1 - x0) * k
                y = y0 + (y1 - y0) * k
                painter.drawLine(x, y0, x, y1)
                painter.drawLine(x0, y, x1, y)
            return
        pad = rect.width() * 0.22
        pen = QPen(color, max(2.0, rect.width() * 0.09))
        pen.setCapStyle(Qt.SquareCap)
        pen.setJoinStyle(Qt.MiterJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        if player == X:
            painter.drawLine(
                rect.left() + pad, rect.top() + pad, rect.right() - pad, rect.bottom() - pad
            )
            painter.drawLine(
                rect.right() - pad, rect.top() + pad, rect.left() + pad, rect.bottom() - pad
            )
        else:
            # Octagonal ring instead of a circle: mechanical Endfield emblem,
            # and the shape alone separates O from the straight-stroke X.
            cx, cy = rect.center().x(), rect.center().y()
            radius = rect.width() / 2.0 - pad
            poly = QPolygonF([QPointF(cx + radius * ux, cy + radius * uy) for ux, uy in _OCT_UNIT])
            painter.drawPolygon(poly)

    def _win_segment(self, line, centers, bounds):
        """Extend a win line across `bounds`."""
        pts = [centers[i] for i in line]
        xs = [p.x() for p in pts]
        x1, x2 = min(xs), max(xs)
        y1 = next(p.y() for p in pts if p.x() == x1)
        y2 = next(p.y() for p in pts if p.x() == x2)
        if x1 == x2:  # vertical line
            top = bounds.top() + bounds.height() * 0.04
            bottom = bounds.bottom() - bounds.height() * 0.04
            return (x1, top), (x1, bottom)
        slope = (y2 - y1) / (x2 - x1)
        margin = bounds.width() * (0.07 if abs(slope) > 0.5 else 0.04)
        p1 = (bounds.left() + margin, y1 + (bounds.left() + margin - x1) * slope)
        p2 = (bounds.right() - margin, y2 + (bounds.right() - margin - x2) * slope)
        return p1, p2

    def _paint_win_line(self, painter, line, centers, color, width, bounds, progress=1.0):
        if line is None:
            return
        (x1, y1), (x2, y2) = self._win_segment(line, centers, bounds)
        x2 = x1 + (x2 - x1) * progress
        y2 = y1 + (y2 - y1) * progress
        pen = QPen(QColor(color), width)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        painter.drawLine(x1, y1, x2, y2)

    def _draw_brackets(self, painter, rect, color, width=2.0, tick=10.0):
        """Targeting brackets (four L-shaped corner ticks) around a rect."""
        pen = QPen(color, width)
        pen.setCapStyle(Qt.SquareCap)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        x0, y0, x1, y1 = rect.left(), rect.top(), rect.right(), rect.bottom()
        corners = (
            ((x0, y0 + tick), (x0, y0), (x0 + tick, y0)),
            ((x1 - tick, y0), (x1, y0), (x1, y0 + tick)),
            ((x0, y1 - tick), (x0, y1), (x0 + tick, y1)),
            ((x1 - tick, y1), (x1, y1), (x1, y1 - tick)),
        )
        for (ax, ay), (bx, by), (cx, cy) in corners:
            painter.drawLine(ax, ay, bx, by)
            painter.drawLine(bx, by, cx, cy)

    # -- Normal ------------------------------------------------------------

    def _paint_normal(self, painter):
        n, cell, ox, oy = self._grid()
        centers = []
        for i in range(9):
            r, c = divmod(i, 3)
            rect = self._cell_rect(r, c, cell, ox, oy)
            self._paint_cell(painter, rect, self.game.board[i], self.flash_cell == i, cell_id=i)
            centers.append(rect.center())
        painter.setPen(QPen(QColor(qtui.PAL["grid_line"]), 1.5))
        for i in range(1, 3):
            x = ox + i * (cell + self.GAP) - self.GAP / 2
            y = oy + i * (cell + self.GAP) - self.GAP / 2
            painter.drawLine(x, oy, x, oy + 3 * cell + 2 * self.GAP)
            painter.drawLine(ox, y, ox + 3 * cell + 2 * self.GAP, y)
        line = micro_win_line(self.game.board)
        if line:
            winner = self.game.board[line[0]]
            bounds = QRectF(ox, oy, 3 * cell + 2 * self.GAP, 3 * cell + 2 * self.GAP)
            self._paint_win_line(
                painter,
                line,
                centers,
                qtui._mark_color(winner),
                cell * 0.12,
                bounds,
                progress=self._win_t,
            )

    # -- Ultimate ----------------------------------------------------------

    def _paint_ultimate(self, painter, clip=None):
        n, cell, ox, oy = self._grid()
        self._paint_macro_regions(painter, cell, ox, oy, clip)
        self._paint_micro_cells(painter, cell, ox, oy, clip)
        self._paint_policy_heat(painter, cell, ox, oy)
        self._paint_grid(painter, cell, ox, oy)
        self._paint_target_brackets(painter, cell, ox, oy)
        self._paint_won_macros(painter, cell, ox, oy, clip)

    def _paint_macro_regions(self, painter, cell, ox, oy, clip=None):
        """Tint each macro chunk by state: won (X/O plate) or the active one."""
        for m in range(9):
            rect = self._macro_rect(m, cell, ox, oy)
            if clip is not None and not clip.intersects(rect):
                continue
            state = self.game.macro[m]
            if state == X:
                painter.setBrush(_qcolor(qtui.PAL["macro_won_x"]))
            elif state == O:
                painter.setBrush(_qcolor(qtui.PAL["macro_won_o"]))
            elif state == "D":
                painter.setBrush(_qcolor(qtui.PAL["macro_won_d"]))
            elif m == self.game.active_macro and self.game.macro_open(m):
                painter.setBrush(_qcolor(qtui.PAL["macro_active"]))
            else:
                continue
            painter.setPen(Qt.NoPen)
            painter.drawRect(rect)

    def _paint_micro_cells(self, painter, cell, ox, oy, clip=None):
        for m in range(9):
            if clip is not None and not clip.intersects(self._macro_rect(m, cell, ox, oy)):
                continue
            mr, mc = divmod(m, 3)
            for i in range(9):
                row = mr * 3 + i // 3
                col = mc * 3 + i % 3
                rect = self._cell_rect(row, col, cell, ox, oy)
                if clip is not None and not clip.intersects(rect):
                    continue
                self._paint_cell(
                    painter, rect, self.game.micro[m][i], self.flash_cell == (m, i), cell_id=(m, i)
                )

    def _paint_policy_heat(self, painter, cell, ox, oy):
        """AZNet policy heat — the empty cells tinted by prior mass, the
        brightest cell being the net's top move (spatial view of the same
        ranking the Best Moves list shows as text). Under the grid lines,
        over the cell fills."""
        if not self._heat:
            return
        pmax = max(self._heat.values()) or 1.0
        painter.setPen(Qt.NoPen)
        for (m, i), p in self._heat.items():
            if p <= 0 or self.game.micro[m][i] != EMPTY:
                continue
            mr, mc = divmod(m, 3)
            rect = self._cell_rect(mr * 3 + i // 3, mc * 3 + i % 3, cell, ox, oy)
            c = QColor(qtui.PAL["active_outline"])
            c.setAlpha(int(30 + 110 * (p / pmax)))
            painter.setBrush(c)
            painter.drawRect(rect)

    def _paint_grid(self, painter, cell, ox, oy):
        """Thin micro grid lines, heavy macro lines every three."""
        painter.setPen(QPen(QColor(qtui.PAL["grid_line"]), 1))
        for i in range(1, 9):
            x = ox + i * (cell + self.GAP) - self.GAP / 2
            y = oy + i * (cell + self.GAP) - self.GAP / 2
            painter.drawLine(x, oy, x, oy + 9 * cell + 8 * self.GAP)
            painter.drawLine(ox, y, ox + 9 * cell + 8 * self.GAP, y)
        painter.setPen(QPen(QColor(qtui.PAL["macro_line"]), 2))
        for i in (3, 6):
            x = ox + i * (cell + self.GAP) - self.GAP / 2
            y = oy + i * (cell + self.GAP) - self.GAP / 2
            painter.drawLine(x, oy, x, oy + 9 * cell + 8 * self.GAP)
            painter.drawLine(ox, y, ox + 9 * cell + 8 * self.GAP, y)

    def _paint_target_brackets(self, painter, cell, ox, oy):
        """Accent-colored targeting brackets on the chunk the player must play in
        (Ultimate); drawn on top and slightly outside the chunk so cells
        don't cover it."""
        if self.game.active_macro is None or not self.game.macro_open(self.game.active_macro):
            return
        rect = self._macro_rect(self.game.active_macro, cell, ox, oy)
        self._draw_brackets(
            painter,
            rect.adjusted(-2.5, -2.5, 2.5, 2.5),
            QColor(qtui.PAL["active_outline"]),
            2.5,
            max(8.0, cell * 0.35),
        )

    def _paint_won_macros(self, painter, cell, ox, oy, clip=None):
        """Sealed macro chunks (X/O wins and full-board draws): a flat, opaque
        field label (no frosted glass — the blurred-under-tint composite read
        as dirty mottling), plus the big X/O/# badge; clicking fades it into
        the real cells. `whole` is the macro-level winning line (the
        "connected" chunks) for the accent tint."""
        whole = micro_win_line(self.game.macro)
        for m in range(9):
            state = self.game.macro[m]
            if state not in _MACRO_SEALED:
                continue
            rect = self._macro_rect(m, cell, ox, oy)
            if clip is not None and not clip.intersects(rect.adjusted(-2.0, -2.0, 2.0, 2.0)):
                continue
            blend = self._reveal_blend(m)
            mb = self._mask_blend.get(m, 1.0)  # win/draw-moment fade-in
            connected = whole is not None and m in whole
            if blend < 1.0:
                self._paint_won_macro_mask(painter, rect, state, connected, blend, mb)
            # accent-highlight the connected winning X/O marks — shown only
            # after clicking (reveal)
            self._paint_won_macro_inner_line(painter, m, cell, ox, oy, blend)
            # dashed owner-colored border on revealed sealed chunks so ownership
            # stays unmistakable once the opaque mask is hidden
            if blend > 0 and not connected:
                self._paint_revealed_macro_border(painter, rect, state, cell, blend)
            # accent outline marks the chunks that make the macro win line
            if connected:
                self._paint_won_macro_outline(painter, rect, cell, mb)

    def _paint_won_macro_mask(self, painter, rect, state, connected, blend, mb):
        """Masked (not yet revealed) chunk: dark base, tint and X/O/# badge."""
        # flat dark base so nothing bleeds through, then the tint
        painter.setPen(Qt.NoPen)
        base = QColor(qtui.PAL["chart_base"])
        base.setAlpha(int(255 * (1.0 - blend) * mb))
        if base.alpha() > 0:
            painter.setBrush(base)
            painter.drawRect(rect)
        if connected:
            fill = QColor(qtui.PAL["win_accent"])
        elif state == "D":
            fill = QColor(qtui.PAL["win_fill_d"])
        else:
            fill = QColor(qtui.PAL["win_fill_x"] if state == X else qtui.PAL["win_fill_o"])
        fill.setAlpha(int(215 * (1.0 - blend) * mb))
        if fill.alpha() > 0:
            painter.setBrush(fill)
            painter.drawRect(rect)
        # ink on the colored plate — a yellow badge on a yellow O plate
        # vanished; the accent plate names its own badge ink
        badge_color = QColor(qtui.PAL["win_accent_mark"] if connected else qtui.PAL["win_mark"])
        badge_color.setAlpha(int(255 * (1.0 - blend) * mb))
        if badge_color.alpha() > 0:
            pad = rect.width() * 0.18
            badge = QRectF(
                rect.left() + pad,
                rect.top() + pad,
                rect.width() - 2 * pad,
                rect.height() - 2 * pad,
            )
            self._paint_mark(painter, badge, state, badge_color)

    def _paint_won_macro_inner_line(self, painter, m, cell, ox, oy, blend):
        """Accent-highlight the revealed chunk's own winning micro line."""
        line = micro_win_line(self.game.micro[m])
        if line is None or blend <= 0:
            return
        conn = QColor(qtui.PAL["win_accent"])
        conn.setAlpha(int(255 * blend))
        mr, mc = divmod(m, 3)
        for idx in line:
            cmark = self.game.micro[m][idx]
            row = mr * 3 + idx // 3
            col = mc * 3 + idx % 3
            crect = self._cell_rect(row, col, cell, ox, oy)
            self._paint_mark(painter, crect, cmark, conn)

    def _paint_revealed_macro_border(self, painter, rect, state, cell, blend):
        """Dashed owner-colored border around a revealed sealed chunk (X / O / Draw)."""
        if state == X:
            color = QColor(qtui.PAL["x"])
        elif state == O:
            color = QColor(qtui.PAL["o"])
        else:
            color = QColor(qtui.PAL["win_fill_d"])
        color.setAlpha(int(210 * blend))
        pen = QPen(color, max(1.8, cell * 0.045), Qt.DashLine)
        pen.setDashPattern([5.0, 3.0])
        pen.setJoinStyle(Qt.MiterJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(rect.adjusted(1.0, 1.0, -1.0, -1.0))

    def _paint_won_macro_outline(self, painter, rect, cell, mb):
        """Accent outline on the chunks that make up the macro winning line."""
        edge = QColor(qtui.PAL["win_accent"])
        edge.setAlpha(int(255 * mb))
        painter.setPen(QPen(edge, max(2.0, cell * 0.06)))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(rect.adjusted(-1.0, -1.0, 1.0, 1.0))
