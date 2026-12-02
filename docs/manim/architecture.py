"""Architecture diagram for the README (a still, not an animation).

One forward pass of transformer/Model.py, bottom to top: the encoder and decoder input windows,
embedding, the encoder (full self-attention) and decoder (masked self-attention, cross-attention),
and the linear head that outputs the next-day close.

Render to PNG with manimgl (3b1b/manim):
    manimgl docs/manim/architecture.py Architecture -s -w -r 1920x1080 --video_dir docs/manim/out
"""
from __future__ import annotations

import numpy as np
from manimlib import (
    BLUE_C, DOWN, GREY_A, GREY_B, LEFT, PI, RIGHT, TEAL_C, UP, YELLOW_C,
    Arrow, ArcBetweenPoints, DashedVMobject, GlowDot, Rectangle, RoundedRectangle, Scene, Text, VGroup, VMobject,
)

# ── look ──────────────────────────────────────────────────────────────────────────────
BG = "#0C0D10"
INK = GREY_A
ENC = BLUE_C
DEC = TEAL_C
HOT = YELLOW_C
FONT = "Menlo"

# ── model facts (defaults in transformer/Interface.py) ────────────────────────────────
SEQ_LEN, LABEL_LEN, N_FEATURES, D_MODEL = 30, 10, 34, 256
SEED = 7

# ── layout ────────────────────────────────────────────────────────────────────────────
ENC_X, DEC_X = -3.7, 3.7
BAR_BASE = -3.55
EMBED_Y = -2.3
BOX_Y, BOX_W, BOX_H = 0.85, 5.6, 3.1
ARC_RISE = 0.5          # tallest arc height


def txt(s: str, size: int = 22, color=INK) -> Text:
    return Text(s, font=FONT, font_size=size).set_fill(color, 1).set_stroke(width=0)


def polyline(*pts) -> VMobject:
    return VMobject().set_points_as_corners([np.array([*p, 0.0]) for p in pts])


def closes() -> np.ndarray:
    """A made-up price path, scaled to bar heights 0.25-0.95."""
    walk = np.cumsum(np.random.default_rng(SEED).normal(0.03, 0.25, SEQ_LEN))
    return 0.25 + 0.7 * (walk - walk.min()) / (np.ptp(walk) + 1e-9)


def bar_row(heights, cx: float, color, width: float, gap: float) -> VGroup:
    g = VGroup(*(Rectangle(width, h).set_fill(color, 0.9).set_stroke(width=0) for h in heights))
    g.arrange(RIGHT, buff=gap, aligned_edge=DOWN).move_to([cx, 0, 0])
    return g.shift((BAR_BASE - g.get_bottom()[1]) * UP)


def embed_strip(row: VGroup, color, name: str) -> VGroup:
    r = RoundedRectangle(row.get_width() + 0.3, 0.42, corner_radius=0.1).set_stroke(color, 1.8)
    r.move_to([row.get_center()[0], EMBED_Y, 0])
    return VGroup(r, txt(name, 17, color).move_to(r))


def arcs(row: VGroup, src: int, targets, y: float, color) -> VGroup:
    xs = [b.get_center()[0] for b in row]
    out = VGroup()
    for t in targets:
        if t == src:
            continue
        a, b = np.array([xs[src], y, 0.0]), np.array([xs[t], y, 0.0])
        theta = 4 * np.arctan(min(ARC_RISE / (abs(b[0] - a[0]) / 2), np.tan(PI / 8)))  # cap the arc height
        out.add(ArcBetweenPoints(a, b, angle=-theta if b[0] > a[0] else theta).set_stroke(color, 1.6, 0.85))
    return out


def block(cx: float, names: list[str], color, title: str) -> tuple[VGroup, list[VGroup]]:
    frame = RoundedRectangle(BOX_W, BOX_H, corner_radius=0.2).set_stroke(color, 2.5).move_to([cx, BOX_Y, 0])
    step = BOX_H / (len(names) + 0.4)
    subs = []
    for i, name in enumerate(names):
        y = BOX_Y - BOX_H / 2 + step * (i + 0.7)
        r = RoundedRectangle(BOX_W - 0.8, step * 0.68, corner_radius=0.1).set_stroke(GREY_B, 1.5).move_to([cx, y, 0])
        subs.append(VGroup(r, txt(name, 20).move_to(r)))
    head = txt(title, 24, color).next_to(frame, UP, buff=0.12).align_to(frame, LEFT)
    return VGroup(frame, head, *subs), subs


def up_arrow(a, b, color) -> Arrow:
    return Arrow(a, b, buff=0.06, thickness=3).set_color(color)


class Architecture(Scene):
    default_camera_config = dict(background_color=BG)

    def construct(self) -> None:
        self.frame.set_width(16)
        h = closes()

        # inputs: the encoder sees 30 days; the decoder sees the last 10 of them plus a blank to fill
        enc_bars = bar_row(h, ENC_X, ENC, width=0.13, gap=0.035)
        dec_bars = bar_row([*h[-LABEL_LEN:], 0.6], DEC_X, DEC, width=0.3, gap=0.08)
        blank = DashedVMobject(dec_bars[-1].copy().set_fill(opacity=0).set_stroke(HOT, 2.5), num_dashes=14)
        dec_bars.remove(dec_bars[-1])
        q = txt("?", 24, HOT).move_to(blank)
        enc_lab = txt(f"x_enc: last {SEQ_LEN} days x {N_FEATURES} features", 19, ENC).next_to(enc_bars, DOWN, buff=0.16)
        dec_lab = txt(f"x_dec: last {LABEL_LEN} days + 1 blank", 19, DEC).next_to(VGroup(dec_bars, blank), DOWN, buff=0.16)

        # embedding: value conv + calendar features + sinusoidal position -> d_model
        enc_emb = embed_strip(enc_bars, ENC, f"embedding: value + calendar + position → {D_MODEL}-d")
        dec_emb = embed_strip(VGroup(dec_bars, blank), DEC, "embedding (same design)")

        # attention patterns, drawn above the embedded tokens
        arc_y = EMBED_Y + 0.3
        dec_row = VGroup(*dec_bars, blank)
        enc_arcs = arcs(enc_bars, 14, range(0, SEQ_LEN, 2), arc_y, ENC)
        dec_arcs = arcs(dec_row, len(dec_row) - 1, range(len(dec_row) - 1), arc_y, HOT)

        enc_box, enc_subs = block(ENC_X, ["self-attention: every day ↔ every day", "feed-forward"], ENC, "Encoder ×3")
        dec_box, dec_subs = block(DEC_X, ["masked self-attention: past only", "cross-attention", "feed-forward"], DEC,
                                  "Decoder ×2")

        # encoder output ("memory") feeds every decoder layer's cross-attention
        top, tgt = enc_box[0].get_top(), dec_subs[1][0].get_left()
        memory = polyline((top[0], top[1]), (top[0], top[1] + 0.7), (-0.15, top[1] + 0.7), (-0.15, tgt[1]))
        memory.set_stroke(ENC, 2.5)
        mem_tip = up_arrow(np.array([-0.15, tgt[1], 0]), tgt, ENC)
        mem_lab = txt("memory", 18, ENC).next_to(memory.get_top(), UP, buff=0.1)

        # head: linear projection to one number
        dtop = dec_box[0].get_top()
        lin = RoundedRectangle(1.7, 0.5, corner_radius=0.1).set_stroke(GREY_B, 1.5).move_to(dtop + 0.95 * UP)
        dot = GlowDot(lin.get_right() + 1.2 * RIGHT, color=HOT, radius=0.5)
        y_lab = txt("ŷ: next-day close", 22, HOT).next_to(dot, UP, buff=0.05)

        self.add(
            enc_bars, dec_bars, blank, q, enc_lab, dec_lab,
            enc_emb, dec_emb, enc_arcs, dec_arcs,
            *(up_arrow(np.array([x, arcs_.get_top()[1] + 0.04, 0]), np.array([x, box[0].get_bottom()[1], 0]), c)
              for x, arcs_, box, c in ((ENC_X, enc_arcs, enc_box, ENC), (DEC_X, dec_arcs, dec_box, DEC))),
            enc_box, dec_box, memory, mem_tip, mem_lab,
            up_arrow(dtop, lin.get_bottom(), DEC), lin, txt("linear", 18).move_to(lin),
            up_arrow(lin.get_right(), dot.get_center() + 0.25 * LEFT, HOT), dot, y_lab,
        )
