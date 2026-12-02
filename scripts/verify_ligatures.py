#!/usr/bin/env python3
"""Verify MonoLisa + OpenMono ligatures across all patched TTF and WOFF2 fonts."""

from __future__ import annotations

import glob
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import uharfbuzz as hb
from fontTools.ttLib import TTFont

MONOLISA_DLIG = [
    "<!---", "--->", "|||>", "<!--", "<|||", "<==>", ">>>=", "-->", "->>", "-<<",
    "!==", "#_(", "##", "###", "####", "/==", "||>", "||=", "|->", "&=", "&^=",
    "&^", "===", "==>", "=>>", "=<<", "=/=", ">->", ">=>", ">>-", ">>=", "<--",
    "<->", "<-<", "<||", "<|>", "<=", "<==", "<=>", "<=<", "<<-", "<<=", "<~>",
    "<~~", "~~>", ">&-", "<&-", "&>>", "&>", "->", "-<", "-~", "!=", "#_", "/>",
    "/=", "|=", "|>", "==", "=>", ">-", ">=", "<-", "<|", "<~", "</", "</>",
    "~-", "~@", "~=", "~>", "~~",
]

MONOLISA_LIGA = [
    "---", "'''", '"""', "...", "..<", "..=", "{|", "[|", ".?", "::", ":::",
    "::=", ":=", ":>", ":<", ";;", "!!", "!!.", "!!!", "?.", "?:", "??", "?=",
    "**", "***", "*>", "*/", "--", "-=", "*=", "+=", "%=", "#:", "#!", "#?",
    "#=", "/*", "///", "//", "/**", "$(", ">&", ">=", "<&", "<=", "&&", "|}",
    "|]", "$>", "..", ".=", "++", "+++", "+>", "=:=", "=!=", ">:", ">>", ">(",
    ">>>", "<(", "<:", "<*", "<*>", "<$", "<$>", "<+", "<+>", "<>", "<<", "<<<",
    "^=", "%%", "\\\\",
]

OPENMONO_CORE = [
    "===", "!==", "!===", "- [ ]", "- [x]", "- [-]", "<!--", "<!---", "</>",
]

EXTRA_LIGATURES = [
    "??=", "&&=", "**=", "//=", "=~", "!~",
    "#[", "#![", "::<", "#{", "#(",
    "<?", "?>", "<%", "%>", "<#", "#>",
    "{{", "}}", "[[", "]]",
    "${", "$[",
    '@"', '$"', '$@"', '@$"', '$$"', '#"',
    'b"', 'r"', 'f"', 'u"', 't"', 'c"', 's"', 'L"', 'U"', 'R"',
    'fr"', 'rf"', 'br"', 'rb"', 'tr"', 'rt"', 'cr"', 'u8"', 'LR"', 'uR"', 'UR"', 'r#"',
    "f'", "r'", "b'", "u'", "t'", "fr'", "br'",
    "0xFF", "1920x1080",
]

# Sequences that MUST NOT trigger spurious ligatures (4+ runs / identifier & closing-quote guards)
GUARD_PLAIN = [
    '""""', "''''", "****", "&&&", "%%%", "{{{", "}}}", "[[[", "]]]",
    "v1x2", "foo0x1", "0xGG",
    '"b"', '"f"', '"r"', '"fr"', '"@"', '"$"', '"#"', '"$@"', '"@$"', '"$$"', '"r#"',
    "foo_b\"", "'b'", "'f'", "don't", "I'm",
]


def verify_one(ttf_path: str) -> tuple[str, int, int, list[str], list[str], list[str]]:
    font = TTFont(ttf_path)
    go = font.getGlyphOrder()
    adv = font["hmtx"]["A"][0]

    # Verify matching WOFF2 loads cleanly too
    woff2_path = ttf_path.replace(f"{os.sep}ttf{os.sep}", f"{os.sep}woff2{os.sep}")[:-4] + ".woff2"
    errors: list[str] = []
    if not os.path.exists(woff2_path):
        errors.append("missing woff2")
    else:
        wf = TTFont(woff2_path)
        if len(wf.getGlyphOrder()) != len(go):
            errors.append(f"woff2 glyph count mismatch: {len(wf.getGlyphOrder())} != {len(go)}")
        wf.close()

    hb_font = hb.Font(hb.Face(hb.Blob.from_file_path(ttf_path)))

    def shape(text: str, feats: dict[str, bool]) -> tuple[list[str], int]:
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(hb_font, buf, feats)
        names = [go[i.codepoint] for i in buf.glyph_infos]
        total_adv = sum(p.x_advance for p in buf.glyph_positions)
        return names, total_adv

    miss_dlig: list[str] = []
    for s in MONOLISA_DLIG:
        base, base_adv = shape(s, {"calt": False})
        calt, calt_adv = shape(s, {"calt": True})
        if calt_adv != base_adv:
            errors.append(f"advance mismatch on {s!r}: {calt_adv} != {base_adv}")
        if calt == base:
            miss_dlig.append(s)

    miss_liga: list[str] = []
    for s in MONOLISA_LIGA:
        base, base_adv = shape(s, {"calt": False})
        calt, calt_adv = shape(s, {"calt": True})
        if calt_adv != base_adv:
            errors.append(f"advance mismatch on {s!r}: {calt_adv} != {base_adv}")
        if calt == base:
            miss_liga.append(s)

    for s in OPENMONO_CORE:
        base, _ = shape(s, {"calt": False})
        calt, _ = shape(s, {"calt": True})
        if calt == base:
            errors.append(f"core OpenMono ligature broken: {s!r}")

    for s in EXTRA_LIGATURES:
        base, base_adv = shape(s, {"calt": False})
        calt, calt_adv = shape(s, {"calt": True})
        if calt_adv != base_adv:
            errors.append(f"advance mismatch on extra {s!r}: {calt_adv} != {base_adv}")
        if calt == base:
            miss_liga.append(s)

    for s in GUARD_PLAIN:
        base, _ = shape(s, {"calt": False})
        calt, _ = shape(s, {"calt": True})
        if calt != base:
            errors.append(f"guard failed on {s!r}: {calt}")

    # Verify ss13 works standalone even when calt is off
    hex_off, _ = shape("0xFF", {"calt": False, "ss13": False})
    hex_on, _ = shape("0xFF", {"calt": False, "ss13": True})
    if hex_off == hex_on:
        errors.append("ss13 0xFF did not substitute")

    font.close()
    return (os.path.basename(ttf_path), len(MONOLISA_DLIG) - len(miss_dlig), len(MONOLISA_LIGA) - len(miss_liga), miss_dlig, miss_liga, errors)


def main() -> int:
    ttf_files = sorted(glob.glob("fonts/*/ttf/*.ttf"))
    total_errors = 0
    partial_styles: list[tuple[str, list[str], list[str]]] = []

    with ProcessPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        for name, d_ok, l_ok, md, ml, errs in ex.map(verify_one, ttf_files):
            if errs:
                total_errors += len(errs)
                print(f"ERROR {name}: {errs}")
            if md or ml:
                partial_styles.append((name, md, ml))

    print(f"Verified {len(ttf_files)} TTF + WOFF2 pairs. Hard errors: {total_errors}")
    full_count = len(ttf_files) - len(partial_styles)
    print(f"100% coverage (72/72 dlig + 74/74 liga): {full_count}/{len(ttf_files)} styles")
    if partial_styles:
        print(f"Styles with zero-shift tight-clearance pairs ({len(partial_styles)}):")
        for name, md, ml in partial_styles[:15]:
            print(f"  {name}: dlig_unshifted={md} liga_unshifted={ml}")
        if len(partial_styles) > 15:
            print(f"  ... and {len(partial_styles) - 15} more")
    return 1 if total_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
