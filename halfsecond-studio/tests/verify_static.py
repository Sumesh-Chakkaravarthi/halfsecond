"""Static integrity, ES module import graph, GLSL shader, CSS token, security,
and genuine LOC audit verifier for HalfSecond Studio.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parent.parent
FRONTEND = STUDIO / "frontend"
BACKEND = STUDIO / "backend"


def check_es_imports() -> list[str]:
    """Verify every relative ES module import resolves cleanly on disk."""
    errors = []
    import_re = re.compile(r"""(?:import|export)\s+[^'"]*?from\s+['"](\.[^'"]+)['"]""")
    for js_file in sorted(FRONTEND.rglob("*.js")):
        text = js_file.read_text(encoding="utf-8")
        for rel in import_re.findall(text):
            target = (js_file.parent / rel).resolve()
            if not target.is_file():
                errors.append(f"Broken import in {js_file.relative_to(STUDIO)}: {rel}")
    return errors


def check_html_assets() -> list[str]:
    errors = []
    index = FRONTEND / "index.html"
    text = index.read_text(encoding="utf-8")
    for attr_val in re.findall(r"""(?:href|src)=['"]([^'"]+)['"]""", text):
        if attr_val.startswith(("http://", "https://", "#", "data:")):
            continue
        target = (FRONTEND / attr_val).resolve()
        if not target.is_file():
            errors.append(f"Missing asset in index.html: {attr_val}")
    return errors


def check_glsl_shaders() -> list[str]:
    errors = []
    shader_file = FRONTEND / "js" / "engine3d" / "shaders.js"
    text = shader_file.read_text(encoding="utf-8")
    count_v = text.count("#version 300 es")
    if count_v < 12:
        errors.append(f"Expected >= 12 GLSL ES 3.00 shaders, found {count_v}")
    # Check balanced braces across shader strings
    for m in re.finditer(r"`(#version 300 es[\s\S]*?)`", text):
        src = m.group(1)
        if src.count("{") != src.count("}"):
            errors.append(f"Unbalanced braces in shader snippet starting: {src[:60]!r}")
        if src.count("(") != src.count(")"):
            errors.append(f"Unbalanced parens in shader snippet starting: {src[:60]!r}")
    return errors


def check_css_tokens() -> list[str]:
    errors = []
    tokens_text = (FRONTEND / "css" / "tokens.css").read_text(encoding="utf-8")
    defined = set(re.findall(r"(--[a-zA-Z0-9_-]+)\s*:", tokens_text))
    for css_file in sorted((FRONTEND / "css").glob("*.css")):
        txt = css_file.read_text(encoding="utf-8")
        for ref in re.findall(r"var\((--[a-zA-Z0-9_-]+)\)", txt):
            if ref not in defined:
                errors.append(f"Undefined CSS var {ref} in {css_file.name}")
    return errors


def check_security_hygiene() -> list[str]:
    errors = []
    for path in list(FRONTEND.rglob("*.js")) + list(BACKEND.rglob("*.py")):
        txt = path.read_text(encoding="utf-8")
        if re.search(r"\beval\s*\(", txt) and "evaluate" not in path.name:
            # Skip simple variable names; only flag real JS/Py eval() calls
            for line in txt.splitlines():
                stripped = line.strip()
                if stripped.startswith(("#", "//", "*")):
                    continue
                if re.search(r"(?<![.\w])eval\s*\(", stripped):
                    errors.append(f"Suspicious eval() in {path.relative_to(STUDIO)}: {stripped[:80]}")
        if path.suffix == ".js" and ("cdn.jsdelivr" in txt or "unpkg.com" in txt or "googleapis.com" in txt):
            errors.append(f"Unexpected external CDN dependency in {path.relative_to(STUDIO)}")
    return errors


def audit_loc() -> tuple[int, dict[str, int]]:
    totals: dict[str, int] = {".py": 0, ".js": 0, ".css": 0, ".html": 0, ".sh": 0}
    total = 0
    for ext in totals:
        for p in sorted(STUDIO.rglob(f"*{ext}")):
            if "__pycache__" in p.parts:
                continue
            lines = len(p.read_text(encoding="utf-8").splitlines())
            totals[ext] += lines
            total += lines
    return total, totals


def main() -> int:
    checks = {
        "ES module imports": check_es_imports(),
        "HTML asset refs": check_html_assets(),
        "GLSL ES 3.00 shaders": check_glsl_shaders(),
        "CSS design tokens": check_css_tokens(),
        "Security & offline hygiene": check_security_hygiene(),
    }
    failed = False
    for name, errs in checks.items():
        if errs:
            failed = True
            print(f"[FAIL] {name}:")
            for e in errs:
                print(f"   - {e}")
        else:
            print(f"[PASS] {name}")

    total, by_ext = audit_loc()
    print(f"\nLOC Audit (pure source files): {total:,} lines")
    for ext, cnt in by_ext.items():
        print(f"  {ext:<6} {cnt:>7,}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
