#!/usr/bin/env python3
"""
Patch OpenMono (OpenMono, OpenMono Nerd, OpenMono Kinky) fonts to cover all
MonoLisa coding and whitespace ligatures by default in `calt`, plus MonoLisa's
optional `ss13` (hexadecimal `0xF` multiply sign).

Architecture:
1. Promote Iosevka's native `dlig` ligature lookups into `calt`, while keeping
   OpenMono's triple-line `===`, `!==`, `!===` equality lookup and removing the
   shift-assignment blocker (`<<=`, `>>=`, `>>>=`).
2. Add pre-calt rules for `/==`, `=/=`, and `/=` using OpenMono's native
   slashed-equals glyphs (from `HSKL` and `dlig`).
3. Add post-calt rules for all remaining MonoLisa coding ligatures
   (`#_`, `#_(`, `&=`, `&^`, `&^=`, `&>`, `>&-`, `<&-`, `~@`, `~=`, `~-`, `-~`)
   and all remaining MonoLisa whitespace/spacing ligatures
   (triple quotes, `**`, `***`, `-=`, `+=`, `%=`, `?=`, `^=`, `#:`, `#!`, `#?`,
    `#=`, `&&`, `>&`, `<&`, `$(`, `$>`, `<$`, `<$>`, `<+`, `+>`, `<+>`, `<(`,
    `>(`, `%%`).
4. Add `ss13` for hexadecimal `0xF` -> `0×F`.
5. Optionally regenerate the matching `.woff2` file.
"""

from __future__ import annotations

import argparse
import copy
import glob
import io
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import uharfbuzz as hb
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables import otTables


def shape_glyph_names(hb_font: hb.Font, glyph_order: list[str], text: str, features: dict[str, bool]) -> list[str]:
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(hb_font, buf, features)
    return [glyph_order[info.codepoint] for info in buf.glyph_infos]


def get_bbox(font: TTFont, glyph_name: str) -> tuple[int, int, int, int] | None:
    glyf = font["glyf"]
    gl = glyf[glyph_name]
    if gl.numberOfContours == 0:
        return None
    gl.recalcBounds(glyf)
    return (gl.xMin, gl.yMin, gl.xMax, gl.yMax)


def get_desheared_x_range(font: TTFont, glyph_name: str, italic_angle: float) -> tuple[float, float] | None:
    """Return (x_min, x_max) measured parallel to the italic slant axis.
    For italic fonts, raw xMax/xMin overestimates horizontal width because the top
    leans right and the bottom leans left; de-shearing each contour point by
    x' = x - y * tan(-italicAngle) gives the true parallel clearance between glyphs.
    """
    glyf = font["glyf"]
    gl = glyf[glyph_name]
    if gl.numberOfContours == 0:
        return None
    if italic_angle == 0.0:
        gl.recalcBounds(glyf)
        return (float(gl.xMin), float(gl.xMax))
    tan_a = math.tan(math.radians(-italic_angle))
    coords, _, _ = gl.getCoordinates(glyf)
    xs = [x - y * tan_a for (x, y) in coords]
    return (min(xs), max(xs))


def add_shifted_glyph(
    font: TTFont,
    base_name: str,
    new_name: str,
    dx: int = 0,
    dy: int = 0,
    italic_angle: float = 0.0,
) -> str:
    """Create a shifted copy of `base_name` as `new_name`, preserving advanceWidth."""
    if new_name in font.getGlyphOrder():
        return new_name

    # Italic slant compensation for vertical shifts (italicAngle is negative for right-leaning italic)
    italic_dx = round(dy * math.tan(math.radians(-italic_angle))) if (dy != 0 and italic_angle != 0.0) else 0
    total_dx = int(round(dx + italic_dx))
    total_dy = int(round(dy))

    glyf = font["glyf"]
    base_gl = glyf[base_name]
    new_gl = copy.deepcopy(base_gl)

    if new_gl.isComposite():
        for comp in new_gl.components:
            if hasattr(comp, "x"):
                comp.x += total_dx
                comp.y += total_dy
    elif new_gl.numberOfContours > 0:
        coords, end_pts, flags = new_gl.getCoordinates(glyf)
        coords.translate((total_dx, total_dy))
        new_gl.coordinates = coords

    if new_gl.numberOfContours != 0:
        new_gl.recalcBounds(glyf)

    # Register glyph in glyph order, glyf, hmtx, and GDEF
    glyph_order = font.getGlyphOrder()
    glyph_order.append(new_name)
    font.setGlyphOrder(glyph_order)
    glyf[new_name] = new_gl

    adv, base_lsb = font["hmtx"][base_name]
    new_lsb = new_gl.xMin if new_gl.numberOfContours != 0 else base_lsb
    font["hmtx"][new_name] = (adv, new_lsb)

    if "GDEF" in font and font["GDEF"].table.GlyphClassDef is not None:
        class_defs = font["GDEF"].table.GlyphClassDef.classDefs
        class_defs[new_name] = class_defs.get(base_name, 1)

    return new_name


def make_coverage(glyphs: list[str], glyph_order_map: dict[str, int] | None = None) -> otTables.Coverage:
    cov = otTables.Coverage()
    unique = list(dict.fromkeys(glyphs))
    if glyph_order_map is not None:
        unique.sort(key=lambda g: glyph_order_map.get(g, 0))
    cov.glyphs = unique
    return cov


def make_single_subst_lookup(mapping: dict[str, str]) -> otTables.Lookup:
    sub = otTables.SingleSubst()
    sub.mapping = dict(mapping)
    lk = otTables.Lookup()
    lk.LookupType = 1
    lk.LookupFlag = 0
    lk.SubTable = [sub]
    lk.SubTableCount = 1
    return lk


def make_chain_rule(
    input_seqs: list[list[str]],
    subst_records: list[tuple[int, int]],
    backtrack: list[list[str]] | None = None,
    lookahead: list[list[str]] | None = None,
    glyph_order_map: dict[str, int] | None = None,
) -> otTables.ChainContextSubst:
    """Build a ChainContextSubst Format 3 subtable.
    Note: backtrack is given in logical left-to-right reading order and reversed
    for OpenType binary order as required by the spec.
    """
    st = otTables.ChainContextSubst()
    st.Format = 3
    bt = list(reversed(backtrack)) if backtrack else []
    la = lookahead or []
    st.BacktrackCoverage = [make_coverage(g, glyph_order_map) for g in bt]
    st.BacktrackGlyphCount = len(st.BacktrackCoverage)
    st.InputCoverage = [make_coverage(g, glyph_order_map) for g in input_seqs]
    st.InputGlyphCount = len(st.InputCoverage)
    st.LookAheadCoverage = [make_coverage(g, glyph_order_map) for g in la]
    st.LookAheadGlyphCount = len(st.LookAheadCoverage)
    st.SubstLookupRecord = []
    for seq_idx, lk_idx in subst_records:
        rec = otTables.SubstLookupRecord()
        rec.SequenceIndex = seq_idx
        rec.LookupListIndex = lk_idx
        st.SubstLookupRecord.append(rec)
    st.SubstCount = len(st.SubstLookupRecord)
    return st


def make_chain_lookup(subtables: list[otTables.ChainContextSubst]) -> otTables.Lookup:
    lk = otTables.Lookup()
    lk.LookupType = 6
    lk.LookupFlag = 0
    lk.SubTable = subtables
    lk.SubTableCount = len(subtables)
    return lk


def append_lookup(gsub: otTables.GSUB, lookup: otTables.Lookup) -> int:
    idx = len(gsub.LookupList.Lookup)
    gsub.LookupList.Lookup.append(lookup)
    gsub.LookupList.LookupCount = len(gsub.LookupList.Lookup)
    return idx


def find_equality_lookups(font: TTFont, calt_lks: set[int], dlig_lks: set[int]) -> tuple[int, int]:
    """Dynamically identify the triple-line equality lookup in `calt - dlig` and
    the double-line equality lookup in `dlig - calt`."""
    gsub = font["GSUB"].table

    def is_eq_lookup(idx: int) -> bool:
        lk = gsub.LookupList.Lookup[idx]
        if lk.LookupType != 6 or len(lk.SubTable) < 4:
            return False
        st0 = lk.SubTable[0]
        return (
            getattr(st0, "Format", None) == 3
            and len(st0.InputCoverage) == 1
            and st0.InputCoverage[0].glyphs == ["equal"]
        )

    calt_eq = [i for i in sorted(calt_lks - dlig_lks) if is_eq_lookup(i)]
    dlig_eq = [i for i in sorted(dlig_lks - calt_lks) if is_eq_lookup(i)]
    if len(calt_eq) != 1 or len(dlig_eq) != 1:
        raise RuntimeError(f"Expected 1 equality lookup each; got calt={calt_eq}, dlig={dlig_eq}")
    return calt_eq[0], dlig_eq[0]


def compute_safe_pair_shift(
    font: TTFont,
    g_left: str,
    g_right: str,
    adv: int,
    max_shift: int,
    min_gap: int,
    italic_angle: float = 0.0,
) -> int:
    """Compute a collision-safe symmetric horizontal shift (in font units) for a pair,
    using de-sheared coordinates so italic glyphs have accurate parallel clearance."""
    r1 = get_desheared_x_range(font, g_left, italic_angle)
    r2 = get_desheared_x_range(font, g_right, italic_angle)
    if r1 is None or r2 is None:
        return 0
    gap = (adv - r1[1]) + r2[0]
    avail = int(gap - min_gap)
    if avail <= 0:
        return 0
    return min(max_shift, avail // 2)


def compute_safe_triple_shift(
    font: TTFont,
    g_left: str,
    g_mid: str,
    g_right: str,
    adv: int,
    max_shift: int,
    min_gap: int,
    italic_angle: float = 0.0,
) -> tuple[int, int]:
    """Compute collision-safe inward shifts (left_dx > 0, right_dx < 0) toward center glyph."""
    r1 = get_desheared_x_range(font, g_left, italic_angle)
    r2 = get_desheared_x_range(font, g_mid, italic_angle)
    r3 = get_desheared_x_range(font, g_right, italic_angle)
    if r1 is None or r2 is None or r3 is None:
        return (0, 0)
    gap_l = (adv - r1[1]) + r2[0]
    gap_r = (adv - r2[1]) + r3[0]
    shift_l = min(max_shift, max(0, int(gap_l - min_gap)))
    shift_r = min(max_shift, max(0, int(gap_r - min_gap)))
    # Keep triples visually balanced
    s = min(shift_l, shift_r)
    return (s, -s)


def patch_font(ttf_path: str, out_ttf_path: str | None = None, out_woff2_path: str | None = None) -> dict[str, int]:
    font = TTFont(ttf_path)
    gsub = font["GSUB"].table
    glyph_order = font.getGlyphOrder()

    # Discover existing feature lookup sets
    feat_map: dict[str, set[int]] = {}
    for fr in gsub.FeatureList.FeatureRecord:
        feat_map.setdefault(fr.FeatureTag, set()).update(fr.Feature.LookupListIndex)

    # Check if already patched (guard against double-patching even with post format 3.0)
    if "ss13" in feat_map:
        raise RuntimeError(f"{ttf_path} appears already patched (ss13 already present)")

    adv = font["hmtx"]["A"][0]
    italic_angle = float(font["post"].italicAngle)

    # Load into HarfBuzz to discover exact native glyph names dynamically
    raw_bytes = open(ttf_path, "rb").read()
    hb_font = hb.Font(hb.Face(hb.Blob(raw_bytes)))

    calt_lks = feat_map["calt"]
    dlig_lks = feat_map["dlig"]
    calt_eq_lk, dlig_eq_lk = find_equality_lookups(font, calt_lks, dlig_lks)

    # Step 1: Promote dlig into calt while keeping OpenMono's triple-line equality
    promoted_calt = sorted((dlig_lks - {dlig_eq_lk}) | {calt_eq_lk})

    # Step 2: Dynamically discover native glyphs for /==, =/=, /=, ==, raised colon, tilde alt,
    # existing calt pair glyphs (??, //, ::, **=), and markdown checkbox brackets
    g_slash_neq, g_eq_2cell = shape_glyph_names(hb_font, glyph_order, "/=", {"calt": False, "HSKL": True})
    g_eq_l, g_slash_mid, g_eq_r = shape_glyph_names(hb_font, glyph_order, "=/=", {"calt": False, "HSKL": True})
    _, g_eq2_mid, g_eq2_right = shape_glyph_names(hb_font, glyph_order, "!==", {"calt": False, "dlig": True})
    g_eq_calt_l, g_eq_calt_r = shape_glyph_names(hb_font, glyph_order, "==", {"calt": True})
    g_colon_raised, _ = shape_glyph_names(hb_font, glyph_order, ":=", {"calt": True})
    g_tilde_alt, _ = shape_glyph_names(hb_font, glyph_order, "~=", {"calt": True})
    g_tilde_dlig_l, g_tilde_dlig_r = shape_glyph_names(hb_font, glyph_order, "~~", {"calt": False, "dlig": True})
    g_q_l, g_q_r = shape_glyph_names(hb_font, glyph_order, "??", {"calt": True})
    g_sl_l, g_sl_r = shape_glyph_names(hb_font, glyph_order, "//", {"calt": True})
    g_ast_low, _ = shape_glyph_names(hb_font, glyph_order, "*=", {"calt": True})
    g_col_l, g_col_r = shape_glyph_names(hb_font, glyph_order, "::", {"calt": True})
    g_col_op_l, g_col_op_r, _ = shape_glyph_names(hb_font, glyph_order, "::=", {"calt": True})
    _, _, g_cb_l, _, g_cb_r = shape_glyph_names(hb_font, glyph_order, "- [ ]", {"calt": True})

    # Scale visual parameters cleanly with advance width (600 -> 450)
    scale = adv / 600.0
    pair_max_shift = max(20, round(55 * scale))
    triple_max_shift = max(28, round(75 * scale))
    # Minimum gap between adjacent glyph bounding boxes to prevent heavy/narrow collisions
    # Estimate stem thickness from hyphen height
    hyphen_bb = get_bbox(font, "hyphen")
    stroke = (hyphen_bb[3] - hyphen_bb[1]) if hyphen_bb else 74
    # Keep a crisp breathing room (scales gently down in ultra-condensed / heavy weights)
    min_gap = max(24, round(min(68, stroke * 0.75) * scale))
    tight_min_gap = max(18, round(min(48, stroke * 0.55) * scale))

    # Build helper cache for shifted glyphs
    shift_cache: dict[tuple[str, int, int], str] = {}

    def shifted(base: str, dx: int = 0, dy: int = 0, tag: str | None = None) -> str:
        key = (base, dx, dy)
        if key in shift_cache:
            return shift_cache[key]
        if dx == 0 and dy == 0:
            return base
        name = tag or f"ml.{base}.x{dx:+d}.y{dy:+d}".replace("+", "p").replace("-", "m")
        add_shifted_glyph(font, base, name, dx=dx, dy=dy, italic_angle=italic_angle)
        shift_cache[key] = name
        return name

    # --- Slash-equals lookups: /==, =/=, /= ---
    # Note: OpenType executes lookups in ascending LookupListIndex order, so by the
    # time this appended lookup runs, `==` inside `/==` has already been shaped into
    # [g_eq_calt_l, g_eq_calt_r]. We match that directly (and also plain `==` as fallback).
    g_slash_neq_3cell = shifted(g_slash_neq, dx=round(adv * 0.5), dy=0, tag="ml.slash.neq3")

    sub_slash_neq3 = append_lookup(gsub, make_single_subst_lookup({"slash": g_slash_neq_3cell}))
    sub_eq2_mid = append_lookup(
        gsub,
        make_single_subst_lookup({k: g_eq2_mid for k in dict.fromkeys(["equal", g_eq_calt_l]) if k != g_eq2_mid}),
    )
    sub_eq2_right = append_lookup(
        gsub,
        make_single_subst_lookup({k: g_eq2_right for k in dict.fromkeys(["equal", g_eq_calt_r]) if k != g_eq2_right}),
    )

    sub_eq_l = append_lookup(gsub, make_single_subst_lookup({"equal": g_eq_l}))
    sub_slash_mid = append_lookup(gsub, make_single_subst_lookup({"slash": g_slash_mid}))
    sub_eq_r = append_lookup(gsub, make_single_subst_lookup({"equal": g_eq_r}))

    sub_slash_neq = append_lookup(gsub, make_single_subst_lookup({"slash": g_slash_neq}))
    sub_eq_2cell = append_lookup(gsub, make_single_subst_lookup({"equal": g_eq_2cell}))

    eq2_l_in = list(dict.fromkeys(["equal", g_eq_calt_l]))
    eq2_r_in = list(dict.fromkeys(["equal", g_eq_calt_r]))
    eq_any = list(dict.fromkeys(["equal", g_eq_calt_l, g_eq_calt_r]))
    slash_eq_rules = [
        # Guards for /==
        make_chain_rule([["slash"], eq2_l_in, eq2_r_in], [], backtrack=[["slash"]]),
        make_chain_rule([["slash"], eq2_l_in, eq2_r_in], [], backtrack=[eq_any]),
        make_chain_rule([["slash"], eq2_l_in, eq2_r_in], [], lookahead=[eq_any]),
        # /== (note: if g_eq_calt_r == g_eq2_right, skip identity sub on index 2)
        make_chain_rule(
            [["slash"], eq2_l_in, eq2_r_in],
            [(0, sub_slash_neq3), (1, sub_eq2_mid)]
            + ([(2, sub_eq2_right)] if any(k != g_eq2_right for k in eq2_r_in) else []),
        ),
        # =/= guards
        make_chain_rule([["equal"], ["slash"], ["equal"]], [], backtrack=[eq_any]),
        make_chain_rule([["equal"], ["slash"], ["equal"]], [], lookahead=[eq_any]),
        # =/=
        make_chain_rule(
            [["equal"], ["slash"], ["equal"]],
            [(0, sub_eq_l), (1, sub_slash_mid), (2, sub_eq_r)],
        ),
        # /= guards (don't match inside //=, /==, =/=)
        make_chain_rule([["slash"], ["equal"]], [], backtrack=[["slash"]]),
        make_chain_rule([["slash"], ["equal"]], [], backtrack=[eq_any]),
        make_chain_rule([["slash"], ["equal"]], [], lookahead=[eq_any]),
        # /=
        make_chain_rule(
            [["slash"], ["equal"]],
            [(0, sub_slash_neq), (1, sub_eq_2cell)],
        ),
    ]
    lk_slash_eq = append_lookup(gsub, make_chain_lookup(slash_eq_rules))

    # --- Post-calt lookups: all remaining MonoLisa coding & whitespace ligatures ---
    # Helper to create single-subst lookups lazily (deduplicated)
    single_sub_cache: dict[tuple[tuple[str, str], ...], int] = {}

    def get_single_sub(mapping: dict[str, str]) -> int:
        # Filter identity mappings
        clean = {k: v for k, v in mapping.items() if k != v}
        key = tuple(sorted(clean.items()))
        if key not in single_sub_cache:
            single_sub_cache[key] = append_lookup(gsub, make_single_subst_lookup(clean))
        return single_sub_cache[key]

    # Midline calculations for vertical alignment of ~ and ^
    eq_bb = get_bbox(font, "equal")
    tilde_bb = get_bbox(font, "asciitilde")
    at_bb = get_bbox(font, "at")
    caret_bb = get_bbox(font, "asciicircum")
    eq_mid = (eq_bb[1] + eq_bb[3]) / 2.0 if eq_bb else 340.0
    tilde_mid = (tilde_bb[1] + tilde_bb[3]) / 2.0 if tilde_bb else 304.0
    at_mid = (at_bb[1] + at_bb[3]) / 2.0 if at_bb else 340.0
    caret_mid = (caret_bb[1] + caret_bb[3]) / 2.0 if caret_bb else 595.0

    dy_tilde_eq = round(eq_mid - tilde_mid)
    dy_tilde_at = round(at_mid - tilde_mid)
    # Gently lower ^ toward midline when paired with & or = (subtle, still clearly ^)
    dy_caret_op = -round((caret_mid - eq_mid) * 0.24)

    tilde_inputs = list(dict.fromkeys(["asciitilde", g_tilde_alt]))

    # Build rules list in strict priority order: 3-char rules before 2-char rules!
    post_rules: list[otTables.ChainContextSubst] = []

    def add_pair_rule(
        g1_in: list[str],
        g2_in: list[str],
        g1_base: str,
        g2_base: str,
        dy1: int = 0,
        dy2: int = 0,
        max_s: int | None = None,
        mgap: int | None = None,
        bt_ignore: list[list[list[str]]] | None = None,
        la_ignore: list[list[list[str]]] | None = None,
        force_min_shift: int = 0,
    ) -> None:
        s = compute_safe_pair_shift(
            font, g1_base, g2_base, adv, max_s if max_s is not None else pair_max_shift, mgap if mgap is not None else min_gap, italic_angle
        )
        if s < force_min_shift:
            s = force_min_shift
        t1 = shifted(g1_base, dx=s, dy=dy1)
        t2 = shifted(g2_base, dx=-s, dy=dy2)
        if t1 == g1_base and t2 == g2_base and dy1 == 0 and dy2 == 0:
            # Ensure even in ultra-tight fonts, if nothing moved we skip empty rules
            return
        for bt in (bt_ignore or []):
            post_rules.append(make_chain_rule([g1_in, g2_in], [], backtrack=bt))
        for la in (la_ignore or []):
            post_rules.append(make_chain_rule([g1_in, g2_in], [], lookahead=la))
        recs: list[tuple[int, int]] = []
        m1 = {g: t1 for g in g1_in if g != t1}
        m2 = {g: t2 for g in g2_in if g != t2}
        if m1:
            recs.append((0, get_single_sub(m1)))
        if m2:
            recs.append((1, get_single_sub(m2)))
        if recs:
            post_rules.append(make_chain_rule([g1_in, g2_in], recs))

    def add_triple_rule(
        g1_in: list[str],
        g2_in: list[str],
        g3_in: list[str],
        g1_base: str,
        g2_base: str,
        g3_base: str,
        dy1: int = 0,
        dy2: int = 0,
        dy3: int = 0,
        max_s: int | None = None,
        mgap: int | None = None,
        bt_ignore: list[list[list[str]]] | None = None,
        la_ignore: list[list[list[str]]] | None = None,
    ) -> None:
        sl, sr = compute_safe_triple_shift(
            font,
            g1_base,
            g2_base,
            g3_base,
            adv,
            max_s if max_s is not None else triple_max_shift,
            mgap if mgap is not None else min_gap,
            italic_angle,
        )
        t1 = shifted(g1_base, dx=sl, dy=dy1)
        t2 = shifted(g2_base, dx=0, dy=dy2)
        t3 = shifted(g3_base, dx=sr, dy=dy3)
        for bt in (bt_ignore or []):
            post_rules.append(make_chain_rule([g1_in, g2_in, g3_in], [], backtrack=bt))
        for la in (la_ignore or []):
            post_rules.append(make_chain_rule([g1_in, g2_in, g3_in], [], lookahead=la))
        recs: list[tuple[int, int]] = []
        m1 = {g: t1 for g in g1_in if g != t1}
        m2 = {g: t2 for g in g2_in if g != t2}
        m3 = {g: t3 for g in g3_in if g != t3}
        if m1:
            recs.append((0, get_single_sub(m1)))
        if m2:
            recs.append((1, get_single_sub(m2)))
        if m3:
            recs.append((2, get_single_sub(m3)))
        if recs:
            post_rules.append(make_chain_rule([g1_in, g2_in, g3_in], recs))

    # ==== 3-CHARACTER MONOLISA LIGATURES (must precede 2-char rules) ====

    # #_( (Clojure discard form)
    add_triple_rule(
        ["numbersign"], ["underscore"], ["parenleft"],
        "numbersign", "underscore", "parenleft",
        mgap=tight_min_gap,
        bt_ignore=[[["numbersign"]]],
    )

    # &^= (Go bit-clear assign)
    add_triple_rule(
        ["ampersand"], ["asciicircum"], ["equal"],
        "ampersand", "asciicircum", "equal",
        dy2=dy_caret_op,
        mgap=tight_min_gap,
        bt_ignore=[[["ampersand"]]],
        la_ignore=[[["equal"]]],
    )

    # >&- and <&- (shell fd close redirections)
    add_triple_rule(
        ["greater"], ["ampersand"], ["hyphen"],
        "greater", "ampersand", "hyphen",
        mgap=tight_min_gap,
        bt_ignore=[[["greater"]]],
        la_ignore=[[["hyphen"]]],
    )
    add_triple_rule(
        ["less"], ["ampersand"], ["hyphen"],
        "less", "ampersand", "hyphen",
        mgap=tight_min_gap,
        bt_ignore=[[["less"]]],
        la_ignore=[[["hyphen"]]],
    )

    # <$> and <+> (Haskell/functional infix operators)
    add_triple_rule(
        ["less"], ["dollar"], ["greater"],
        "less", "dollar", "greater",
        bt_ignore=[[["less"]]],
        la_ignore=[[["greater"]]],
    )
    add_triple_rule(
        ["less"], ["plus"], ["greater"],
        "less", "plus", "greater",
        bt_ignore=[[["less"]]],
        la_ignore=[[["greater"]]],
    )

    # ''' and """ (triple quotes — ignore 4+ runs)
    add_triple_rule(
        ["quotesingle"], ["quotesingle"], ["quotesingle"],
        "quotesingle", "quotesingle", "quotesingle",
        bt_ignore=[[["quotesingle"]]],
        la_ignore=[[["quotesingle"]]],
    )
    add_triple_rule(
        ["quotedbl"], ["quotedbl"], ["quotedbl"],
        "quotedbl", "quotedbl", "quotedbl",
        bt_ignore=[[["quotedbl"]]],
        la_ignore=[[["quotedbl"]]],
    )

    # *** (triple asterisk — ignore 4+ runs and /*** doc comments)
    add_triple_rule(
        ["asterisk"], ["asterisk"], ["asterisk"],
        "asterisk", "asterisk", "asterisk",
        bt_ignore=[[["asterisk"]], [["slash"]]],
        la_ignore=[[["asterisk"]], [["slash"]]],
    )

    # ==== EXTRA 3-CHARACTER OPERATORS (JS/TS/Python/Rust) ====

    # ??= (JS/TS nullish coalescing assignment)
    q_l_in = list(dict.fromkeys(["question", g_q_l]))
    q_r_in = list(dict.fromkeys(["question", g_q_r]))
    add_triple_rule(
        q_l_in, q_r_in, ["equal"],
        "question", "question", "equal",
        bt_ignore=[[q_l_in]],
        la_ignore=[[["equal"]]],
    )

    # &&= (JS/TS logical AND assignment — must precede &&)
    add_triple_rule(
        ["ampersand"], ["ampersand"], ["equal"],
        "ampersand", "ampersand", "equal",
        mgap=tight_min_gap,
        bt_ignore=[[["ampersand"]]],
        la_ignore=[[["equal"]]],
    )

    # **= (JS/TS/Python exponentiation assignment)
    ast_in = list(dict.fromkeys(["asterisk", g_ast_low]))
    add_triple_rule(
        ast_in, ast_in, ["equal"],
        g_ast_low, g_ast_low, "equal",
        bt_ignore=[[ast_in], [["slash"]]],
        la_ignore=[[["equal"]]],
    )

    # //= (Python floor-division assignment)
    sl_l_in = list(dict.fromkeys(["slash", g_sl_l]))
    sl_r_in = list(dict.fromkeys(["slash", g_sl_r]))
    add_triple_rule(
        sl_l_in, sl_r_in, ["equal"],
        "slash", "slash", "equal",
        bt_ignore=[[sl_l_in]],
        la_ignore=[[["equal"]]],
    )

    # #![ (Rust inner attribute — must precede #!)
    add_triple_rule(
        ["numbersign"], ["exclam"], ["bracketleft"],
        "numbersign", "exclam", "bracketleft",
        mgap=tight_min_gap,
        bt_ignore=[[["numbersign"]]],
        la_ignore=[[["bracketleft"]]],
    )

    # ::< (Rust turbofish — uses raised colon matching ::=)
    col_l_in = list(dict.fromkeys(["colon", g_col_l, g_col_op_l, g_colon_raised]))
    col_r_in = list(dict.fromkeys(["colon", g_col_r, g_col_op_r, g_colon_raised]))
    add_triple_rule(
        col_l_in, col_r_in, ["less"],
        g_colon_raised, g_colon_raised, "less",
        bt_ignore=[[col_l_in]],
        la_ignore=[[["less"]]],
    )

    # - [-] (Markdown dash-in-box checkbox, matching OpenMono's - [ ] and - [x])
    if g_cb_l != "bracketleft" and g_cb_r != "bracketright":
        sub_cb_l = get_single_sub({"bracketleft": g_cb_l})
        sub_cb_r = get_single_sub({"bracketright": g_cb_r})
        post_rules.append(
            make_chain_rule(
                [["bracketleft"], ["hyphen"], ["bracketright"]],
                [(0, sub_cb_l), (2, sub_cb_r)],
                backtrack=[["hyphen"], ["space"]],
            )
        )

    # ==== 2-CHARACTER MONOLISA CODING LIGATURES ====

    # #_ (Clojure discard)
    add_pair_rule(
        ["numbersign"], ["underscore"],
        "numbersign", "underscore",
        mgap=tight_min_gap,
        bt_ignore=[[["numbersign"]]],
        la_ignore=[[["underscore"]]],
    )

    # &=, &^, &> (Go / shell ampersand operators)
    add_pair_rule(
        ["ampersand"], ["equal"],
        "ampersand", "equal",
        mgap=tight_min_gap,
        bt_ignore=[[["ampersand"]]],
        la_ignore=[[["equal"]]],
    )
    add_pair_rule(
        ["ampersand"], ["asciicircum"],
        "ampersand", "asciicircum",
        dy2=dy_caret_op,
        mgap=tight_min_gap,
        bt_ignore=[[["ampersand"]]],
    )
    add_pair_rule(
        ["ampersand"], ["greater"],
        "ampersand", "greater",
        mgap=tight_min_gap,
        bt_ignore=[[["ampersand"]]],
        la_ignore=[[["greater"]]],
    )

    # ~=, ~-, -~, ~@ (tilde combinations — using midline-aligned tilde!)
    add_pair_rule(
        tilde_inputs, ["equal"],
        "asciitilde", "equal",
        dy1=dy_tilde_eq,
        mgap=tight_min_gap,
        bt_ignore=[[tilde_inputs]],
        la_ignore=[[["equal"]]],
    )
    # For ~- and -~, align tilde cleanly to hyphen's midline (matching ~~ height!)
    add_pair_rule(
        tilde_inputs, ["hyphen"],
        "asciitilde", "hyphen",
        dy1=dy_tilde_eq,
        mgap=tight_min_gap,
        bt_ignore=[[tilde_inputs]],
        la_ignore=[[["hyphen"]]],
    )
    add_pair_rule(
        ["hyphen"], tilde_inputs,
        "hyphen", "asciitilde",
        dy2=dy_tilde_eq,
        mgap=tight_min_gap,
        bt_ignore=[[["hyphen"]]],
        la_ignore=[[tilde_inputs]],
    )
    add_pair_rule(
        tilde_inputs, ["at"],
        "asciitilde", "at",
        dy1=dy_tilde_at,
        mgap=tight_min_gap,
        bt_ignore=[[tilde_inputs]],
    )

    # =~ and !~ (Ruby/Perl/Bash/Elixir regex match & non-match)
    add_pair_rule(
        ["equal"], tilde_inputs,
        "equal", "asciitilde",
        dy2=dy_tilde_eq,
        mgap=tight_min_gap,
        bt_ignore=[[["equal"]]],
        la_ignore=[[tilde_inputs]],
    )
    add_pair_rule(
        ["exclam"], tilde_inputs,
        "exclam", "asciitilde",
        dy2=dy_tilde_eq,
        mgap=tight_min_gap,
        bt_ignore=[[["exclam"]]],
        la_ignore=[[tilde_inputs]],
    )

    # #[ , #{ , #( (Rust attributes, Clojure sets/fns, Erlang/Elixir maps)
    add_pair_rule(
        ["numbersign"], ["bracketleft"],
        "numbersign", "bracketleft",
        mgap=tight_min_gap,
        bt_ignore=[[["numbersign"]]],
        la_ignore=[[["bracketleft"]]],
    )
    add_pair_rule(
        ["numbersign"], ["braceleft"],
        "numbersign", "braceleft",
        mgap=tight_min_gap,
        bt_ignore=[[["numbersign"]]],
        la_ignore=[[["braceleft"]]],
    )
    add_pair_rule(
        ["numbersign"], ["parenleft"],
        "numbersign", "parenleft",
        mgap=tight_min_gap,
        bt_ignore=[[["numbersign"]]],
    )

    # Template & markup delimiters: <?, ?>, <%, %>, <#, #>
    add_pair_rule(
        ["less"], ["question"], "less", "question",
        bt_ignore=[[["less"]]], la_ignore=[[["question"]]],
    )
    add_pair_rule(
        ["question"], ["greater"], "question", "greater",
        bt_ignore=[[["question"]]], la_ignore=[[["greater"]]],
    )
    add_pair_rule(
        ["less"], ["percent"], "less", "percent",
        bt_ignore=[[["less"]]], la_ignore=[[["percent"]]],
    )
    add_pair_rule(
        ["percent"], ["greater"], "percent", "greater",
        bt_ignore=[[["percent"]]], la_ignore=[[["greater"]]],
    )
    add_pair_rule(
        ["less"], ["numbersign"], "less", "numbersign",
        bt_ignore=[[["less"]]], la_ignore=[[["numbersign"]]],
    )
    add_pair_rule(
        ["numbersign"], ["greater"], "numbersign", "greater",
        bt_ignore=[[["numbersign"]]], la_ignore=[[["greater"]]],
    )

    # Double brackets/braces: {{, }}, [[, ]] (ignore 3+ runs)
    add_pair_rule(
        ["braceleft"], ["braceleft"], "braceleft", "braceleft",
        bt_ignore=[[["braceleft"]]], la_ignore=[[["braceleft"]]],
    )
    add_pair_rule(
        ["braceright"], ["braceright"], "braceright", "braceright",
        bt_ignore=[[["braceright"]]], la_ignore=[[["braceright"]]],
    )
    add_pair_rule(
        ["bracketleft"], ["bracketleft"], "bracketleft", "bracketleft",
        bt_ignore=[[["bracketleft"]]], la_ignore=[[["bracketleft"]]],
    )
    add_pair_rule(
        ["bracketright"], ["bracketright"], "bracketright", "bracketright",
        bt_ignore=[[["bracketright"]]], la_ignore=[[["bracketright"]]],
    )

    # ==== 2-CHARACTER MONOLISA WHITESPACE / SPACING LIGATURES ====

    # ** (double asterisk — exponentiation / pointer-to-pointer; ignore /*, */, /**)
    add_pair_rule(
        ["asterisk"], ["asterisk"],
        "asterisk", "asterisk",
        bt_ignore=[[["asterisk"]], [["slash"]]],
        la_ignore=[[["asterisk"]], [["slash"]]],
    )

    # -=, +=, %=, ?=, ^= (compound assignment & test operators)
    add_pair_rule(
        ["hyphen"], ["equal"], "hyphen", "equal",
        bt_ignore=[[["hyphen"]]], la_ignore=[[["equal"]]],
    )
    add_pair_rule(
        ["plus"], ["equal"], "plus", "equal",
        bt_ignore=[[["plus"]]], la_ignore=[[["equal"]]],
    )
    add_pair_rule(
        ["percent"], ["equal"], "percent", "equal",
        bt_ignore=[[["percent"]]], la_ignore=[[["equal"]]],
    )
    add_pair_rule(
        ["question"], ["equal"], "question", "equal",
        bt_ignore=[[["question"]]], la_ignore=[[["equal"]]],
    )
    add_pair_rule(
        ["asciicircum"], ["equal"], "asciicircum", "equal",
        dy1=dy_caret_op,
        bt_ignore=[[["asciicircum"]]], la_ignore=[[["equal"]]],
    )

    # #:, #!, #?, #= (hash pairs; #: uses OpenMono's raised colon!)
    colon_inputs = list(dict.fromkeys(["colon", g_colon_raised]))
    add_pair_rule(
        ["numbersign"], colon_inputs, "numbersign", g_colon_raised,
        bt_ignore=[[["numbersign"]]], la_ignore=[[colon_inputs]],
    )
    add_pair_rule(
        ["numbersign"], ["exclam"], "numbersign", "exclam",
        bt_ignore=[[["numbersign"]]], la_ignore=[[["exclam"]]],
    )
    add_pair_rule(
        ["numbersign"], ["question"], "numbersign", "question",
        bt_ignore=[[["numbersign"]]], la_ignore=[[["question"]]],
    )
    add_pair_rule(
        ["numbersign"], ["equal"], "numbersign", "equal",
        bt_ignore=[[["numbersign"]]], la_ignore=[[["equal"]]],
    )

    # && (logical AND — ignore &&&)
    add_pair_rule(
        ["ampersand"], ["ampersand"], "ampersand", "ampersand",
        mgap=tight_min_gap,
        bt_ignore=[[["ampersand"]]], la_ignore=[[["ampersand"]]],
    )

    # >& and <& (shell / functional redirection pairs)
    add_pair_rule(
        ["greater"], ["ampersand"], "greater", "ampersand",
        bt_ignore=[[["greater"]]], la_ignore=[[["ampersand"]]],
    )
    add_pair_rule(
        ["less"], ["ampersand"], "less", "ampersand",
        bt_ignore=[[["less"]]], la_ignore=[[["ampersand"]]],
    )

    # $(, ${, $[, $>, <$, <+, +>, <(, >(
    add_pair_rule(
        ["dollar"], ["parenleft"], "dollar", "parenleft",
        bt_ignore=[[["dollar"]]],
    )
    add_pair_rule(
        ["dollar"], ["braceleft"], "dollar", "braceleft",
        bt_ignore=[[["dollar"]]],
    )
    add_pair_rule(
        ["dollar"], ["bracketleft"], "dollar", "bracketleft",
        bt_ignore=[[["dollar"]]],
    )
    add_pair_rule(
        ["dollar"], ["greater"], "dollar", "greater",
        bt_ignore=[[["less"]]], la_ignore=[[["greater"]]],
    )
    add_pair_rule(
        ["less"], ["dollar"], "less", "dollar",
        bt_ignore=[[["less"]]], la_ignore=[[["greater"]]],
    )
    add_pair_rule(
        ["less"], ["plus"], "less", "plus",
        bt_ignore=[[["less"]]], la_ignore=[[["plus"], ["greater"]]],
    )
    add_pair_rule(
        ["plus"], ["greater"], "plus", "greater",
        bt_ignore=[[["plus"], ["less"]]], la_ignore=[[["greater"]]],
    )
    add_pair_rule(
        ["less"], ["parenleft"], "less", "parenleft",
        bt_ignore=[[["less"]]],
    )
    add_pair_rule(
        ["greater"], ["parenleft"], "greater", "parenleft",
        bt_ignore=[[["greater"]]],
    )

    # %% (double percent — ignore %%%)
    add_pair_rule(
        ["percent"], ["percent"], "percent", "percent",
        mgap=tight_min_gap,
        bt_ignore=[[["percent"]]], la_ignore=[[["percent"]]],
    )

    lk_post_monolisa = append_lookup(gsub, make_chain_lookup(post_rules))

    # --- String-starter ligatures (C#, Python, Rust, C/C++, Scala, Swift, Obj-C) ---
    # Placed in their own lookup right after lk_post_monolisa so triple quotes (`"""`, `'''`)
    # have already shaped; we handle both regular quotes and triple-quote-prefixed strings
    # (e.g. `f"""`, `$"""`, `r'''`), while strictly guarding against closing quotes like `"b"`
    # or identifier endings like `foo_b"`.
    dec_digits = [
        g for g in ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
        if g in glyph_order
    ]
    hex_digits = dec_digits + [
        g for g in ["A", "B", "C", "D", "E", "F", "a", "b", "c", "d", "e", "f"]
        if g in glyph_order
    ]
    ident_chars = [
        g for g in (
            [chr(c) for c in range(ord("A"), ord("Z") + 1)]
            + [chr(c) for c in range(ord("a"), ord("z") + 1)]
            + ["underscore"]
        )
        if g in glyph_order
    ]
    ident_or_digit_or_quote = list(dict.fromkeys(ident_chars + dec_digits + ["quotedbl", "quotesingle"]))
    quote_bt = ["quotedbl", "quotesingle"]

    # Track the shifted first-quote glyphs from """ and ''' so f""" / $""" / r''' tighten nicely too!
    q3_dbl_first = shifted(
        "quotedbl",
        dx=compute_safe_triple_shift(font, "quotedbl", "quotedbl", "quotedbl", adv, triple_max_shift, min_gap, italic_angle)[0],
    )
    q3_sgl_first = shifted(
        "quotesingle",
        dx=compute_safe_triple_shift(font, "quotesingle", "quotesingle", "quotesingle", adv, triple_max_shift, min_gap, italic_angle)[0],
    )

    str_rules: list[otTables.ChainContextSubst] = []

    def add_str_triple(
        g1: str,
        g2: str,
        quote_g: str,
        is_ident: bool,
        extra_bt: list[list[str]] | None = None,
    ) -> None:
        if g1 not in glyph_order or g2 not in glyph_order or quote_g not in glyph_order:
            return
        sl, sr = compute_safe_triple_shift(font, g1, g2, quote_g, adv, triple_max_shift, tight_min_gap, italic_angle)
        t1 = shifted(g1, dx=sl)
        t3 = shifted(quote_g, dx=sr)
        if t1 == g1 and t3 == quote_g:
            return
        bt_list = [ident_or_digit_or_quote] if is_ident else [quote_bt]
        if extra_bt:
            bt_list.extend(extra_bt)
        for bt in bt_list:
            str_rules.append(make_chain_rule([[g1], [g2], [quote_g]], [], backtrack=[bt]))
        recs: list[tuple[int, int]] = []
        if t1 != g1:
            recs.append((0, get_single_sub({g1: t1})))
        if t3 != quote_g:
            recs.append((2, get_single_sub({quote_g: t3})))
        if recs:
            str_rules.append(make_chain_rule([[g1], [g2], [quote_g]], recs))

    def add_str_pair(
        g1: str,
        quote_g: str,
        is_ident: bool,
        extra_bt: list[list[str]] | None = None,
    ) -> None:
        if g1 not in glyph_order or quote_g not in glyph_order:
            return
        s = compute_safe_pair_shift(font, g1, quote_g, adv, pair_max_shift, tight_min_gap, italic_angle)
        t1 = shifted(g1, dx=s)
        t2 = shifted(quote_g, dx=-s)
        if t1 == g1 and t2 == quote_g:
            return
        bt_list = [ident_or_digit_or_quote] if is_ident else [quote_bt]
        if extra_bt:
            bt_list.extend(extra_bt)
        for bt in bt_list:
            str_rules.append(make_chain_rule([[g1], [quote_g]], [], backtrack=[bt]))
        recs: list[tuple[int, int]] = []
        if t1 != g1:
            recs.append((0, get_single_sub({g1: t1})))
        if t2 != quote_g:
            recs.append((1, get_single_sub({quote_g: t2})))
        if recs:
            str_rules.append(make_chain_rule([[g1], [quote_g]], recs))

        # Also pull the prefix slightly right before triple-quoted strings (e.g. f""", $""", r''')
        q3_g = q3_dbl_first if quote_g == "quotedbl" else q3_sgl_first
        if q3_g != quote_g and t1 != g1:
            for bt in bt_list:
                str_rules.append(make_chain_rule([[g1], [q3_g]], [], backtrack=[bt]))
            str_rules.append(make_chain_rule([[g1], [q3_g]], [(0, get_single_sub({g1: t1}))]))

    # 3-char string starters (must precede 2-char starters!)
    # C# interpolated verbatim & raw: $@", @$", $$"
    add_str_triple("dollar", "at", "quotedbl", is_ident=False, extra_bt=[["dollar"]])
    add_str_triple("at", "dollar", "quotedbl", is_ident=False, extra_bt=[["at"]])
    add_str_triple("dollar", "dollar", "quotedbl", is_ident=False, extra_bt=[["dollar"]])
    # Rust raw string with delimiter: r#"
    add_str_triple("r", "numbersign", "quotedbl", is_ident=True)
    # Python / Rust 2-letter prefixes (double & single quotes): fr, rf, br, rb, tr, rt, cr
    for g1, g2 in [("f", "r"), ("r", "f"), ("b", "r"), ("r", "b"), ("t", "r"), ("r", "t"), ("c", "r")]:
        add_str_triple(g1, g2, "quotedbl", is_ident=True)
        if g1 != "c":  # Rust c-strings use double quotes only
            add_str_triple(g1, g2, "quotesingle", is_ident=True)
    # C++ multi-char prefixes: u8", LR", uR", UR"
    for g1, g2 in [("u", "eight"), ("L", "R"), ("u", "R"), ("U", "R")]:
        add_str_triple(g1, g2, "quotedbl", is_ident=True)

    # 2-char symbol string starters: C# / Obj-C @", C# $", Swift #"
    # Guard against preceding partner symbol / ident so closing quotes in "$@" / "@$" / "r#" stay plain!
    add_str_pair("at", "quotedbl", is_ident=False, extra_bt=[["at"], ["dollar"]])
    add_str_pair("dollar", "quotedbl", is_ident=False, extra_bt=[["dollar"], ["at"]])
    add_str_pair("numbersign", "quotedbl", is_ident=False, extra_bt=[["numbersign"], ident_chars])

    # 2-char letter string starters:
    # Python / Rust / Scala / C++ double-quote: f", r", b", u", t", c", s", L", U", R", F", B"
    for ch in ["f", "r", "b", "u", "t", "c", "s", "L", "U", "R", "F", "B"]:
        add_str_pair(ch, "quotedbl", is_ident=True)
    # Python / Rust / C++ single-quote (avoiding English contractions like I'm / don't):
    for ch in ["f", "r", "b", "u", "t", "L", "U"]:
        add_str_pair(ch, "quotesingle", is_ident=True)

    lk_str_prefixes = append_lookup(gsub, make_chain_lookup(str_rules))

    # --- Multiplication sign `x` -> `×` for hex (`0xFF`) and dimensions (`1920x1080`) ---
    # Enabled by default in `calt` AND exposed under `ss13`, with identifier backtrack
    # guards so names like `v1x2` or `p0x1` stay plain `x`.

    lk_mul_x: int | None = None
    if "multiply" in glyph_order and "zero" in glyph_order and "x" in glyph_order:
        sub_x_mul = append_lookup(gsub, make_single_subst_lookup({"x": "multiply"}))
        mul_rules = [
            # Ignore identifier-prefixed tokens like foo0x1 or v1x2
            make_chain_rule([["x"]], [], backtrack=[ident_chars, dec_digits]),
            # Hex literal: 0xFF / 0x1a (not followed by non-hex letter like 0xG)
            make_chain_rule([["x"]], [(0, sub_x_mul)], backtrack=[["zero"]], lookahead=[hex_digits]),
            # Dimensions / multiplication: 1920x1080, 2x3
            make_chain_rule([["x"]], [(0, sub_x_mul)], backtrack=[dec_digits], lookahead=[dec_digits]),
        ]
        lk_mul_x = append_lookup(gsub, make_chain_lookup(mul_rules))

        # Also expose under ss13 feature record for editors toggling ss13 explicitly
        feat_rec = otTables.FeatureRecord()
        feat_rec.FeatureTag = "ss13"
        feat_rec.Feature = otTables.Feature()
        feat_rec.Feature.FeatureParams = None
        feat_rec.Feature.LookupListIndex = [lk_mul_x]
        feat_rec.Feature.LookupCount = 1
        ss13_feat_idx = len(gsub.FeatureList.FeatureRecord)
        gsub.FeatureList.FeatureRecord.append(feat_rec)
        gsub.FeatureList.FeatureCount = len(gsub.FeatureList.FeatureRecord)

        for sr in gsub.ScriptList.ScriptRecord:
            if sr.Script.DefaultLangSys is not None:
                sr.Script.DefaultLangSys.FeatureIndex.append(ss13_feat_idx)
                sr.Script.DefaultLangSys.FeatureCount = len(sr.Script.DefaultLangSys.FeatureIndex)
            for lsr in sr.Script.LangSysRecord:
                lsr.LangSys.FeatureIndex.append(ss13_feat_idx)
                lsr.LangSys.FeatureCount = len(lsr.LangSys.FeatureIndex)

    # Final calt lookup list (sorted ascending per OpenType spec):
    # 1) Promoted Iosevka dlig + OpenMono triple-line equality
    # 2) Slash-equals (/==, =/=, /=)
    # 3) Post-calt MonoLisa + extra coding/whitespace ligatures
    # 4) Hex & dimension multiply (0xFF, 1920x1080)
    extra_calt = [lk_slash_eq, lk_post_monolisa, lk_str_prefixes] + ([lk_mul_x] if lk_mul_x is not None else [])
    final_calt = sorted(promoted_calt + extra_calt)

    for fr in gsub.FeatureList.FeatureRecord:
        if fr.FeatureTag == "calt":
            fr.Feature.LookupListIndex = list(final_calt)
            fr.Feature.LookupCount = len(final_calt)

    # Sort all Coverage tables in our newly added lookups by glyph ID (OpenType spec)
    gid_map = {g: i for i, g in enumerate(font.getGlyphOrder())}
    for lk_idx in extra_calt:
        for st in gsub.LookupList.Lookup[lk_idx].SubTable:
            for cov_list in (
                getattr(st, "BacktrackCoverage", []),
                getattr(st, "InputCoverage", []),
                getattr(st, "LookAheadCoverage", []),
            ):
                for cov in cov_list:
                    cov.glyphs.sort(key=lambda g: gid_map.get(g, 0))

    # Save TTF
    target_ttf = out_ttf_path or ttf_path
    os.makedirs(os.path.dirname(os.path.abspath(target_ttf)), exist_ok=True)
    font.flavor = None
    font.save(target_ttf)

    # Save WOFF2 if requested
    if out_woff2_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_woff2_path)), exist_ok=True)
        font.flavor = "woff2"
        font.save(out_woff2_path)

    new_glyph_count = sum(1 for g in font.getGlyphOrder() if g.startswith("ml."))
    font.close()
    return {"new_glyphs": new_glyph_count, "calt_lookups": len(final_calt)}


def _patch_one(args: tuple[str, str, str | None]) -> tuple[str, dict[str, int]]:
    ttf_in, ttf_out, woff2_out = args
    stats = patch_font(ttf_in, ttf_out, woff2_out)
    return (os.path.basename(ttf_in), stats)


def main() -> int:
    parser = argparse.ArgumentParser(description="Patch OpenMono fonts with MonoLisa ligatures.")
    parser.add_argument("--fonts-dir", default="fonts", help="Root fonts directory containing family subdirs")
    parser.add_argument("--single", help="Patch a single TTF file (for testing)")
    parser.add_argument("--out-ttf", help="Output TTF path (with --single)")
    parser.add_argument("--out-woff2", help="Output WOFF2 path (with --single)")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 4, help="Parallel worker processes")
    args = parser.parse_args()

    if args.single:
        stats = patch_font(args.single, args.out_ttf, args.out_woff2)
        print(f"Patched {args.single}: {stats}")
        return 0

    ttf_files = sorted(glob.glob(os.path.join(args.fonts_dir, "*", "ttf", "*.ttf")))
    if not ttf_files:
        print(f"No TTF files found under {args.fonts_dir}", file=sys.stderr)
        return 1

    tasks = []
    for ttf_path in ttf_files:
        woff2_path = ttf_path.replace(f"{os.sep}ttf{os.sep}", f"{os.sep}woff2{os.sep}")[:-4] + ".woff2"
        tasks.append((ttf_path, ttf_path, woff2_path))

    print(f"Patching {len(tasks)} font styles (TTF + WOFF2) with {args.jobs} workers...")
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for i, (name, stats) in enumerate(ex.map(_patch_one, tasks), 1):
            if i == 1 or i % 25 == 0 or i == len(tasks):
                print(f"  [{i:3d}/{len(tasks)}] {name} (+{stats['new_glyphs']} glyphs, {stats['calt_lookups']} calt lookups)")
    print("Done!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
