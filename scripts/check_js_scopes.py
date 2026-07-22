"""Flag identifiers a browser file uses but never declares.

`node --check` only parses. It happily accepts `if (!placed)` when nothing called `placed`
exists, and the ReferenceError only shows up when a user clicks the right thing -- which is
how two broken builds reached the app in one afternoon, both from scripted edits that
silently failed to match and left half a rename behind.

This is deliberately crude: strip comments and strings, split the file into its top-level
functions, collect what each one declares (parameters, const/let/var, nested function
names) plus everything declared at module level, and report uses that match nothing. It
does not model blocks, hoisting or closures, so it can only be trusted in the direction
that matters: a name it flags really is undeclared in that function.

    .venv/bin/python -u scripts/check_js_scopes.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted((ROOT / "static" / "js").glob("*.js")) + sorted((ROOT / "scripts").glob("*.mjs"))

# Anything resolved by the browser, the language, or an import.
GLOBALS = {
    "window", "document", "console", "Math", "JSON", "Object", "Array", "Number", "String",
    "Boolean", "Set", "Map", "Promise", "Error", "Infinity", "NaN", "undefined", "null",
    "true", "false", "this", "arguments", "fetch", "crypto", "requestAnimationFrame",
    "setTimeout", "clearTimeout", "Image", "Float32Array", "Float64Array", "Int32Array",
    "Uint32Array", "Uint8Array", "isNaN", "parseFloat", "parseInt", "process", "globalThis",
    "structuredClone", "performance", "URL", "Blob", "TextDecoder", "Date", "Symbol",
}
KEYWORDS = {
    "if", "else", "for", "while", "do", "return", "const", "let", "var", "function", "class",
    "new", "typeof", "instanceof", "in", "of", "break", "continue", "switch", "case",
    "default", "throw", "try", "catch", "finally", "await", "async", "yield", "delete",
    "void", "export", "import", "from", "as", "extends", "super", "static", "get", "set",
}
IDENTIFIER = re.compile(r"(?<![.\w$])([A-Za-z_$][\w$]*)")
DECLARATION = re.compile(r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)")
DESTRUCTURED = re.compile(r"\b(?:const|let|var)\s*[\[{]([^\]}]*)[\]}]")
FUNCTION = re.compile(r"\bfunction\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)\)")
ARROW_PARAMS = re.compile(r"\(([^()]*)\)\s*=>")
BARE_ARROW = re.compile(r"(?<![.\w$])([A-Za-z_$][\w$]*)\s*=>")
IMPORTED = re.compile(r"import\s*(?:\*\s*as\s*([\w$]+)|{([^}]*)}|([\w$]+))\s*from")
CLASS_METHOD = re.compile(r"^\s{2}(?:async\s+|\*)?([A-Za-z_$][\w$]*)\s*\(([^)]*)\)\s*{", re.M)


def strip_noise(source: str) -> str:
    source = re.sub(r"/\*.*?\*/", " ", source, flags=re.S)
    source = re.sub(r"//[^\n]*", " ", source)
    source = re.sub(r"`(?:\\.|[^`\\])*`", " '' ", source, flags=re.S)
    source = re.sub(r"'(?:\\.|[^'\\])*'", " '' ", source)
    source = re.sub(r'"(?:\\.|[^"\\])*"', " '' ", source)
    # Object literal keys and labels are not uses of a variable.
    return re.sub(r"([A-Za-z_$][\w$]*)\s*:", " ", source)


def names_in(text: str) -> set[str]:
    found: set[str] = set(DECLARATION.findall(text))
    for group in DESTRUCTURED.findall(text):
        found.update(part.strip().split(":")[-1].strip() for part in group.split(",") if part.strip())
    for name, params in FUNCTION.findall(text):
        found.add(name)
        found.update(_params(params))
    for params in ARROW_PARAMS.findall(text):
        found.update(_params(params))
    found.update(BARE_ARROW.findall(text))
    for method, params in CLASS_METHOD.findall(text):
        found.add(method)
        found.update(_params(params))
    found.update(re.findall(r"\bclass\s+([A-Za-z_$][\w$]*)", text))
    found.update(re.findall(r"\bcatch\s*\(\s*([A-Za-z_$][\w$]*)", text))
    return {name for name in found if name}


def _params(params: str) -> set[str]:
    out: set[str] = set()
    for part in params.split(","):
        part = part.split("=")[0].strip().lstrip(".")
        if re.fullmatch(r"[A-Za-z_$][\w$]*", part):
            out.add(part)
        else:
            out.update(re.findall(r"[A-Za-z_$][\w$]*", part))
    return out


def top_level_bodies(text: str) -> list[tuple[str, str]]:
    """Each top-level `function name(...) { ... }`, by brace matching."""
    bodies = []
    for match in re.finditer(r"^(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\(", text, re.M):
        start = text.find("{", match.end())
        if start < 0:
            continue
        depth = 0
        for index in range(start, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    bodies.append((match.group(1), text[match.start():index + 1]))
                    break
    return bodies


def check(path: Path) -> list[str]:
    source = strip_noise(path.read_text())
    module = names_in(source) | GLOBALS | KEYWORDS
    for group in IMPORTED.findall(source):
        for part in group:
            module.update(re.findall(r"[A-Za-z_$][\w$]*", part))

    problems = []
    for name, body in top_level_bodies(source):
        known = module | names_in(body)
        for used in set(IDENTIFIER.findall(body)):
            if used not in known:
                problems.append(f"{path.relative_to(ROOT)}: {name}() uses undeclared `{used}`")
    return problems


def main() -> None:
    problems = [problem for path in FILES for problem in check(path)]
    for problem in sorted(problems):
        print(problem)
    print(f"\n{len(FILES)} files checked, {len(problems)} undeclared identifier(s)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
