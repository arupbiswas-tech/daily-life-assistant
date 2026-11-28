"""Build docs/tutorial.html from docs/tutorial/tutorial.src.html.

The tutorial never contains hand-copied code: every code block is read from the real
project files when you build, so it always matches the code that runs (and passes CI).
The build fails if any line of any project source file is left out of the tutorial.

Run from the repository root (needs uv, or any Python with Pygments installed):

    uv run --no-project --with pygments python docs/tutorial/build.py

Placeholders you can use in the source file:

    {{file PATH}}                        the whole file
    {{lines PATH 10-42}}                 a range of lines
    {{py PATH from=NAME to=NAME}}        top-level Python definitions from NAME to NAME
                                         (from=^ is the start of the file, to=$ the end)
    {{cmd LANG}} ... {{/cmd}}            a command or snippet to type (not a project file)
"""

import ast
import base64
import html
import re
import subprocess
import sys
from pathlib import Path

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import TextLexer, get_lexer_by_name, get_lexer_for_filename
from pygments.util import ClassNotFound

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).with_name("tutorial.src.html")
OUTPUT = ROOT / "docs" / "tutorial.html"

# Files in the repository that are not code (or are generated) and need no listing
NOT_COVERED = re.compile(
    r"\.(png|pdf|svg)$|uv\.lock$|package-lock\.json$|^LICENSE$|^README\.md$|^docs/tutorial"
)

LEXER_BY_NAME = {
    "Dockerfile": "docker",
    ".gitignore": "text",
    ".dockerignore": "text",
    ".env.example": "bash",
    ".python-version": "text",
    "nginx.conf": "nginx",
}


def lexer_for(path: str):
    name = Path(path).name
    if name in LEXER_BY_NAME:
        return get_lexer_by_name(LEXER_BY_NAME[name])
    if name.endswith(".tsx"):
        for candidate in ("tsx", "typescript"):
            try:
                return get_lexer_by_name(candidate)
            except ClassNotFound:
                continue
    try:
        return get_lexer_for_filename(name)
    except ClassNotFound:
        return TextLexer()


class Coverage:
    """Remembers which lines of which files the tutorial has shown."""

    def __init__(self):
        self.shown: dict[str, set[int]] = {}
        self.blocks_per_file: dict[str, int] = {}

    def add(self, path: str, start: int, end: int) -> int:
        self.shown.setdefault(path, set()).update(range(start, end + 1))
        self.blocks_per_file[path] = self.blocks_per_file.get(path, 0) + 1
        return self.blocks_per_file[path]

    def missing(self) -> list[str]:
        problems = []
        tracked = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.split()
        for path in tracked:
            if NOT_COVERED.search(path):
                continue
            lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
            needed = {i for i, line in enumerate(lines, 1) if line.strip()}
            left_out = sorted(needed - self.shown.get(path, set()))
            if left_out:
                problems.append(f"{path}: lines {compress(left_out)} are not in the tutorial")
        return problems


def compress(numbers: list[int]) -> str:
    ranges, start = [], numbers[0]
    for prev, cur in zip(numbers, numbers[1:] + [None], strict=True):
        if cur != prev + 1:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = cur
    return ", ".join(ranges)


def read_lines(path: str) -> list[str]:
    file = ROOT / path
    if not file.exists():
        sys.exit(f"Tutorial refers to a missing file: {path}")
    return file.read_text(encoding="utf-8").splitlines()


def python_range(path: str, first: str, last: str) -> tuple[int, int]:
    """Line range covering top-level definitions `first`..`last` (with decorators/comments)."""
    lines = read_lines(path)
    tree = ast.parse("\n".join(lines))
    nodes = tree.body

    def names(node) -> set[str]:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return {node.name}
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            return {t.id for t in targets if isinstance(t, ast.Name)}
        return set()

    def start_line(node) -> int:
        decorators = getattr(node, "decorator_list", [])
        line = min([node.lineno] + [d.lineno for d in decorators])
        # Include comment lines directly above the definition
        while line > 1 and lines[line - 2].lstrip().startswith("#"):
            line -= 1
        return line

    def index_of(name: str) -> int:
        for i, node in enumerate(nodes):
            if name in names(node):
                return i
        sys.exit(f"{path}: no top-level definition called {name!r}")

    start = 1 if first == "^" else start_line(nodes[index_of(first)])
    if last == "$":
        end = len(lines)
    else:
        # Also take unnamed statements that follow (e.g. `app.add_middleware(...)`)
        nxt = index_of(last) + 1
        while nxt < len(nodes) and not names(nodes[nxt]):
            nxt += 1
        end = start_line(nodes[nxt]) - 1 if nxt < len(nodes) else len(lines)
    while end > start and not lines[end - 1].strip():  # trim trailing blank lines
        end -= 1
    return start, end


def code_block(path: str, start: int, end: int, coverage: Coverage) -> str:
    lines = read_lines(path)
    total = len(lines)
    snippet = "\n".join(lines[start - 1 : end])
    part = coverage.add(path, start, end)
    whole = start == 1 and end >= total - 1
    if whole:
        badge, where = "Create this file", "whole file"
    elif part == 1:
        badge, where = "Create this file (part 1)", f"lines {start}–{end} of {total}"
    else:
        badge, where = f"Add to this file (part {part})", f"lines {start}–{end} of {total}"
    body = highlight(snippet, lexer_for(path), HtmlFormatter(nowrap=True))
    return (
        f'<figure class="code"><figcaption><span class="badge">{badge}</span>'
        f'<code class="path">{html.escape(path)}</code><span class="where">{where}</span>'
        f'<button class="copy" type="button">Copy</button></figcaption>'
        f'<pre class="highlight"><code>{body}</code></pre></figure>'
    )


def command_block(lang: str, text: str) -> str:
    text = text.strip("\n")
    try:
        lexer = get_lexer_by_name(lang)
    except ClassNotFound:
        lexer = TextLexer()
    label = {"powershell": "PowerShell", "bash": "Terminal", "text": "Example"}.get(lang, lang)
    body = highlight(text, lexer, HtmlFormatter(nowrap=True))
    return (
        f'<figure class="code cmd"><figcaption><span class="badge cmd-badge">{label}</span>'
        f'<button class="copy" type="button">Copy</button></figcaption>'
        f'<pre class="highlight"><code>{body}</code></pre></figure>'
    )


def build_toc(page: str) -> str:
    items = re.findall(r'<h2 id="([^"]+)">(.*?)</h2>', page)
    links = "\n".join(
        f'<li><a href="#{anchor}">{re.sub(r"<[^>]+>", "", title)}</a></li>'
        for anchor, title in items
    )
    return f"<ol>\n{links}\n</ol>"


def main() -> None:
    coverage = Coverage()
    page = SOURCE.read_text(encoding="utf-8")

    page = re.sub(
        r"\{\{cmd (\w+)\}\}\n(.*?)\{\{/cmd\}\}",
        lambda m: command_block(m.group(1), m.group(2)),
        page,
        flags=re.S,
    )

    def replace(match: re.Match) -> str:
        kind, args = match.group(1), match.group(2).split()
        path = args[0]
        if kind == "file":
            return code_block(path, 1, len(read_lines(path)), coverage)
        if kind == "lines":
            start, end = (int(n) for n in args[1].split("-"))
            return code_block(path, start, end, coverage)
        options = dict(a.split("=", 1) for a in args[1:])
        return code_block(path, *python_range(path, options["from"], options["to"]), coverage)

    page = re.sub(r"\{\{(file|lines|py) ([^}]+)\}\}", replace, page)

    # Embed images so the tutorial is one self-contained file
    def inline_image(match: re.Match) -> str:
        data = base64.b64encode((OUTPUT.parent / match.group(1)).read_bytes()).decode()
        return f'src="data:image/png;base64,{data}"'

    page = re.sub(r'src="([\w./-]+\.png)"', inline_image, page)
    page = page.replace("{{toc}}", build_toc(page))
    page = page.replace(
        "{{pygments_css}}", HtmlFormatter(style="github-dark").get_style_defs(".highlight")
    )

    # Only our own placeholder names count (code may contain e.g. GitHub's ${{ github.ref }})
    if leftovers := re.findall(r"\{\{/?(?:file|lines|py|cmd|toc|pygments_css)\b[^}]*\}\}", page):
        sys.exit(f"Unknown placeholders: {leftovers}")
    if problems := coverage.missing():
        sys.exit("The tutorial is missing code:\n  " + "\n  ".join(problems))

    OUTPUT.write_text(page, encoding="utf-8")
    files = len(coverage.shown)
    lines = sum(len(s) for s in coverage.shown.values())
    print(f"Wrote {OUTPUT.relative_to(ROOT)}: {files} files, {lines} lines of code, all covered.")


if __name__ == "__main__":
    main()
