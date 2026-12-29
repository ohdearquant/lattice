#!/usr/bin/env python3
"""Check that the documentation names what the code has.

Exit status:
  0  the documentation is current
  1  it is not; one line per problem, starting with the file to change
  2  an input could not be read or parsed, or a list taken from it is empty

Without --release the version is not checked, because main sits between releases.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path, PurePosixPath
from typing import NamedTuple

ARCHITECTURE = "docs/architecture.md"
COMMANDS = "docs/capability-matrix.md"
HTTP_API = "docs/serve-http-api.md"
MODELS = "docs/models.md"
RELEASE = "docs/RELEASE.md"
PINNED = ("README.md", "docs/getting-started.md")
EMBEDDING_MODEL = "crates/embed/src/model.rs"
CLI = "crates/serve/src/bin/lattice/main.rs"
SERVERS = (CLI, "crates/serve/src/bin/lattice_serve/main.rs")
PUBLISH = "scripts/publish.sh"


class Unreadable(Exception):
    pass


def read(root: Path, path: str) -> str:
    try:
        return (root / path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise Unreadable(f"{path}: cannot read: {error}") from error


# Rust ------------------------------------------------------------------------


class Rust(NamedTuple):
    """One source file without comments and test-only items.

    `code` also has the contents of its literals blanked, so brackets and
    keywords found there are real. Both strings keep the offsets of the file.
    """

    path: str
    text: str
    code: str

    def unreadable(self, offset: int, message: str) -> Unreadable:
        line = self.code.count("\n", 0, offset) + 1
        return Unreadable(f"{self.path}:{line}: {message}")


_TOKEN = re.compile(
    r"//[^\n]*"
    r"|/\*"
    r'|(?<![A-Za-z0-9_])[bc]?r(?P<hashes>#*)"'
    r'|"'
    # A lifetime has no closing quote and must not start a literal.
    r"|'(?:\\(?:u\{[^}']*\}|x[0-9A-Fa-f]{2}|.)|[^\\'\n])'"
)
_STRING_REST = re.compile(r'(?:[^"\\]|\\.)*"', re.DOTALL)
_ATTRIBUTE = re.compile(r"\s*#\s*(!?)\s*\[")
_ITEM = re.compile(
    r"\s*(?:pub\b(?:\s*\([^)]*\))?\s*)?"
    r"(?:unsafe|async|const|extern|fn|mod|struct|enum|union|impl|use|trait|static|type|macro_rules)\b"
)


def blank(text: str) -> str:
    return re.sub(r"[^\n]", " ", text)


def mask(path: str, source: str) -> Rust:
    text, code, pos = [], [], 0
    while True:
        token = _TOKEN.search(source, pos)
        if token is None:
            break
        start, end, opening = token.start(), token.end(), token.group()
        text.append(source[pos:start])
        code.append(source[pos:start])
        if opening == "/*":
            depth = 1
            while depth:
                edge = re.compile(r"/\*|\*/").search(source, end)
                if edge is None:
                    raise Unreadable(f"{path}: unterminated comment")
                depth += 1 if edge.group() == "/*" else -1
                end = edge.end()
        elif opening.endswith('"') and not opening.startswith("//"):
            closing = '"' + (token.group("hashes") or "")
            if token.group("hashes") is None:
                rest = _STRING_REST.match(source, end)
                end = rest.end() if rest else -1
            else:
                found = source.find(closing, end)
                end = found + len(closing) if found >= 0 else -1
            if end < 0:
                raise Unreadable(f"{path}: unterminated string")
        pos = end
        whole = source[start:end]
        if opening.startswith(("//", "/*")):
            text.append(blank(whole))
            code.append(blank(whole))
            continue
        text.append(whole)
        if opening.startswith("'"):
            code.append("'" + blank(whole[1:-1]) + "'")
        else:
            code.append(opening + blank(whole[len(opening) : -len(closing)]) + closing)
    text.append(source[pos:])
    code.append(source[pos:])
    return Rust(path, "".join(text), "".join(code))


def closing_bracket(rust: Rust, start: int) -> int:
    depth = 0
    for bracket in re.compile(r"[\[\](){}]").finditer(rust.code, start):
        depth += 1 if bracket.group() in "([{" else -1
        if depth == 0:
            return bracket.start()
    raise rust.unreadable(start, "unclosed bracket")


def split_commas(code: str, start: int, end: int) -> list[tuple[int, int]]:
    parts, depth, begin = [], 0, start
    for mark in re.compile(r"[\[\](){},]").finditer(code, start, end):
        if mark.group() == ",":
            if depth == 0:
                parts.append((begin, mark.start()))
                begin = mark.end()
        else:
            depth += 1 if mark.group() in "([{" else -1
    parts.append((begin, end))
    return [(a, b) for a, b in parts if code[a:b].strip()]


def attributes(rust: Rust, pos: int) -> tuple[list[tuple[int, int]], int]:
    spans = []
    while True:
        opening = _ATTRIBUTE.match(rust.code, pos)
        if opening is None:
            return spans, pos
        pos = closing_bracket(rust, opening.end() - 1) + 1
        spans.append((opening.end(), pos - 1))


def is_test_only(attribute: str) -> bool:
    cfg = re.fullmatch(r"\s*cfg\s*\((.*)\)\s*", attribute, re.DOTALL)
    if cfg is None:
        return False
    every = re.fullmatch(r"\s*all\s*\((.*)\)\s*", cfg.group(1), re.DOTALL)
    terms = every.group(1) if every else cfg.group(1)
    return any(terms[a:b].strip() == "test" for a, b in split_commas(terms, 0, len(terms)))


def item_end(rust: Rust, pos: int) -> int:
    code = rust.code
    pos = attributes(rust, pos)[1]
    # The commas of a generic list belong to an item; elsewhere a comma ends
    # the variant, field or match arm that the attribute is on.
    is_item = _ITEM.match(code, pos) is not None
    while True:
        mark = re.compile(r"[\[\](){};,]").search(code, pos)
        if mark is None:
            return len(code)
        kind = mark.group()
        if kind == ";" or (kind == "," and not is_item):
            return mark.end()
        if kind in ")]}":
            return mark.start()
        if kind == ",":
            pos = mark.end()
            continue
        pos = closing_bracket(rust, mark.start()) + 1
        if kind == "{" and (
            is_item or not re.compile(r"\s*(?:[,;.?=|)\]}]|else\b)").match(code, pos)
        ):
            return pos


def without_tests(rust: Rust) -> Rust:
    text, code, kept, pos = [], [], 0, 0
    while True:
        opening = re.compile(r"#\s*(!?)\s*\[").search(rust.code, pos)
        if opening is None:
            break
        pos = closing_bracket(rust, opening.end() - 1) + 1
        if not is_test_only(rust.code[opening.end() : pos - 1]):
            continue
        if opening.group(1):
            return Rust(rust.path, blank(rust.text), blank(rust.code))
        pos = item_end(rust, pos)
        for parts, whole in ((text, rust.text), (code, rust.code)):
            parts.append(whole[kept : opening.start()])
            parts.append(blank(whole[opening.start() : pos]))
        kept = pos
    text.append(rust.text[kept:])
    code.append(rust.code[kept:])
    return Rust(rust.path, "".join(text), "".join(code))


def read_rust(root: Path, path: str) -> Rust:
    return without_tests(mask(path, read(root, path)))


class Variant(NamedTuple):
    name: str
    attributes: list[tuple[int, int]]
    fields: tuple[int, int]


def enum_variants(rust: Rust, name: str) -> list[Variant]:
    found = list(re.finditer(rf"\benum\s+{name}\s*\{{", rust.code))
    if len(found) != 1:
        raise Unreadable(f"{rust.path}: expected one enum {name}, found {len(found)}")
    opening = found[0].end() - 1
    variants = []
    for start, end in split_commas(rust.code, opening + 1, closing_bracket(rust, opening)):
        spans, pos = attributes(rust, start)
        ident = re.compile(r"\s*([A-Za-z_]\w*)").match(rust.code, pos, end)
        if ident is None:
            raise rust.unreadable(pos, f"cannot read a variant of enum {name}")
        variants.append(Variant(ident.group(1), spans, (ident.end(), end)))
    if not variants:
        raise Unreadable(f"{rust.path}: enum {name} has no variants")
    return variants


def function_body(rust: Rust, name: str) -> tuple[int, int]:
    found = list(re.finditer(rf"\bfn\s+{name}\b[^{{;]*\{{", rust.code))
    if len(found) != 1:
        raise Unreadable(f"{rust.path}: expected one fn {name}, found {len(found)}")
    opening = found[0].end() - 1
    return opening + 1, closing_bracket(rust, opening)


def binary_sources(root: Path, entry: str) -> list[Rust]:
    """The files a binary is built from outside its tests, found by its `mod` lines."""
    sources, seen, pending = [], {entry}, [entry]
    while pending:
        path = pending.pop()
        rust = read_rust(root, path)
        sources.append(rust)
        included = re.search(r"\binclude\s*!", rust.code)
        if included:
            raise rust.unreadable(included.start(), "include! is not followed")
        here = PurePosixPath(path)
        owns_folder = path == entry or here.name == "mod.rs"
        folder = here.parent if owns_folder else here.with_suffix("")
        inline = [
            (block.group(1), block.start(), closing_bracket(rust, block.end() - 1))
            for block in re.finditer(r"\bmod\s+(\w+)\s*\{", rust.code)
        ]
        declared = re.finditer(
            r"((?:#\s*\[[^\]]*\]\s*)*)(?:pub\b(?:\s*\([^)]*\))?\s*)?\bmod\s+(\w+)\s*;", rust.code
        )
        for module in declared:
            outer = [name for name, start, end in inline if start < module.start(2) < end]
            renamed = re.search(
                r'\bpath\s*=\s*"([^"]+)"', rust.text[module.start(1) : module.end(1)]
            )
            if renamed:
                base = folder.joinpath(*outer) if outer else here.parent
                choices = [base / renamed.group(1)]
            else:
                base = folder.joinpath(*outer)
                choices = [base / f"{module.group(2)}.rs", base / module.group(2) / "mod.rs"]
            target = next((str(c) for c in choices if (root / c).is_file()), None)
            if target is None:
                raise rust.unreadable(module.start(2), f"no file for mod {module.group(2)}")
            if target not in seen:
                seen.add(target)
                pending.append(target)
    return sources


def routes(root: Path, entry: str) -> set[str]:
    paths = set()
    for rust in binary_sources(root, entry):
        for call in re.finditer(r"\.\s*(route|nest)(?:_service)?\s*\(", rust.code):
            opening = call.end() - 1
            arguments = split_commas(rust.code, opening + 1, closing_bracket(rust, opening))
            if not arguments:
                continue
            first = rust.text[slice(*arguments[0])].strip()
            literal = re.fullmatch(r'"([^"\\]+)"', first)
            if literal and call.group(1) == "route":
                paths.add(literal.group(1))
            elif literal:
                raise rust.unreadable(call.start(), "a nested router changes its route paths")
            # A router's `route` takes a path and a handler. Other methods of
            # that name take more arguments and register nothing.
            elif len(arguments) == 2 and call.group(1) == "route":
                raise rust.unreadable(call.start(), f"route path is not a string literal: {first}")
    if not paths:
        raise Unreadable(f"{entry}: no routes found")
    return paths


def kebab(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "-", name).lower()


def subcommands(rust: Rust, enum: str = "Command", prefix: str = "") -> tuple[set[str], set[str]]:
    """The commands a user can run, and the names that only group others."""
    commands, groups = set(), set()
    variants = enum_variants(rust, enum)
    start = re.search(rf"\benum\s+{enum}\b", rust.code).start()
    before = max(rust.code.rfind(mark, 0, start) for mark in ";}") + 1
    if "rename_all" in rust.code[before:start]:
        raise rust.unreadable(start, f"enum {enum} renames its commands")
    for variant in variants:
        name = kebab(variant.name)
        for begin, end in variant.attributes:
            attribute = rust.code[begin:end]
            if not re.match(r"\s*(?:command|clap)\b", attribute):
                continue
            if re.search(r"\b(?:flatten|external_subcommand)\b", attribute):
                raise rust.unreadable(begin, f"cannot list the commands of {variant.name}")
            renamed = re.search(r"\bname\s*=\s*", attribute)
            if renamed:
                literal = re.compile(r'"([^"\\]+)"').match(rust.text, begin + renamed.end())
                if literal is None:
                    raise rust.unreadable(begin, f"cannot read the name of {variant.name}")
                name = literal.group(1)
        nested = re.search(
            r"#\s*\[\s*(?:command|clap)\s*\(\s*subcommand\s*\)\s*\]"
            r"\s*(?:pub\s+)?(?:\w+\s*:\s*)?(?:\w+\s*::\s*)*(\w+)",
            rust.code[slice(*variant.fields)],
        )
        if nested:
            groups.add(prefix + name)
            inner = subcommands(rust, nested.group(1), f"{prefix}{name} ")
            commands |= inner[0]
            groups |= inner[1]
        else:
            commands.add(prefix + name)
    return commands, groups


# Manifests, scripts and Markdown -----------------------------------------------


def toml_table(root: Path, path: str, table: str) -> str:
    lines, inside = [], False
    for line in read(root, path).splitlines():
        line = re.sub(r"""^((?:[^"'#]|"(?:[^"\\]|\\.)*"|'[^']*')*)#.*$""", r"\1", line).rstrip()
        if line.startswith("["):
            inside = line == f"[{table}]"
        elif inside:
            lines.append(line)
    if not lines:
        raise Unreadable(f"{path}: no [{table}] table")
    return "\n".join(lines)


def toml_string(path: str, table: str, key: str) -> str:
    found = re.search(rf'^{key}\s*=\s*"([^"]+)"$', table, re.MULTILINE)
    if found is None:
        raise Unreadable(f"{path}: cannot read {key}")
    return found.group(1)


class Crate(NamedTuple):
    directory: str
    name: str
    published: bool


def read_crate(root: Path, directory: str) -> Crate:
    path = f"{directory}/Cargo.toml"
    package = toml_table(root, path, "package")
    publish = re.search(r"^publish\b(.*)$", package, re.MULTILINE)
    setting = publish.group(1).replace(" ", "") if publish else "=true"
    if setting not in ("=true", "=false"):
        raise Unreadable(f"{path}: cannot read publish")
    return Crate(directory, toml_string(path, package, "name"), setting == "=true")


def workspace_crates(root: Path) -> list[Crate]:
    workspace = toml_table(root, "Cargo.toml", "workspace")
    found = re.search(r"^members\s*=\s*\[([^\]]*)\]", workspace, re.MULTILINE)
    members = re.findall(r'"([^"]+)"', found.group(1)) if found else []
    if not members:
        raise Unreadable("Cargo.toml: no workspace members found")
    if any(re.search(r"[*?\[]", member) for member in members):
        raise Unreadable("Cargo.toml: workspace members with a wildcard are not expanded")
    return [read_crate(root, member) for member in members]


def model_crates(root: Path) -> list[Crate]:
    try:
        folders = sorted(p.name for p in (root / "crates/models").iterdir() if (p / "Cargo.toml").exists())
    except OSError as error:
        raise Unreadable(f"crates/models: cannot read: {error}") from error
    if not folders:
        raise Unreadable("crates/models: no crates found")
    return [read_crate(root, f"crates/models/{folder}") for folder in folders]


def tables(text: str, *columns: str) -> list[list[dict[str, str]]]:
    """The rows of every table whose header has all of `columns`."""
    blocks: list[list[list[str]]] = []
    fenced = inside = False
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("```"):
            fenced = not fenced
        if fenced or not line.startswith("|"):
            inside = False
            continue
        if not inside:
            blocks.append([])
            inside = True
        row = line[1:-1] if line.endswith("|") else line[1:]
        blocks[-1].append([cell.strip() for cell in re.split(r"(?<!\\)\|", row)])
    return [
        [dict(zip(block[0], row)) for row in block[2:]]
        for block in blocks
        if set(columns) <= set(block[0])
    ]


def table_rows(path: str, text: str, *columns: str) -> list[dict[str, str]]:
    rows = [row for table in tables(text, *columns) for row in table]
    if not rows:
        raise Unreadable(f"{path}: no table with the columns {', '.join(columns)}")
    return rows


def code_span(cell: str) -> str:
    span = re.search(r"`([^`]+)`", cell)
    return span.group(1) if span else cell


def mentions(text: str, name: str) -> bool:
    return re.search(rf"(?<![\w.-]){re.escape(name)}(?!\.?\w|-)", text) is not None


def documents_route(text: str, path: str) -> bool:
    end = r"(?![\w/{-])"
    if path == "/":
        # A lone slash is common in prose, so the root route needs its method.
        return re.search(rf"\b(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS) /{end}", text) is not None
    # The second lookbehind admits an example URL such as localhost:8080/health.
    start = r"(?:(?<![\w}-])|(?<=:\d{4}))"
    return re.search(rf"{start}{re.escape(path)}{end}", text) is not None


# Rules -----------------------------------------------------------------------


def check_models(root: Path, problems: list[str]) -> str:
    text = read(root, MODELS)
    crates = model_crates(root)
    for crate in crates:
        if not any(mentions(text, name) for name in (PurePosixPath(crate.directory).name, crate.name)):
            problems.append(f"{MODELS}: model crate {crate.name} ({crate.directory}) is missing")

    rust = read_rust(root, EMBEDDING_MODEL)
    variants = [variant.name for variant in enum_variants(rust, "EmbeddingModel")]
    path = r"\b(?:EmbeddingModel|Self)\s*::\s*(\w+)"
    remote = set(re.findall(path, rust.code[slice(*function_body(rust, "is_remote"))]))
    if not remote or not remote <= set(variants):
        raise Unreadable(f"{EMBEDDING_MODEL}: cannot read the remote variants from is_remote")
    identifiers = dict(
        re.findall(path + r'\s*=>\s*\{?\s*"([^"]+)"', rust.text[slice(*function_body(rust, "model_id"))])
    )
    if not identifiers:
        raise Unreadable(f"{EMBEDDING_MODEL}: no model identifiers found in model_id")
    local = [variant for variant in variants if variant not in remote]
    if not local:
        raise Unreadable(f"{EMBEDDING_MODEL}: enum EmbeddingModel has no local variants")
    for variant in local:
        names = [variant] + ([identifiers[variant]] if variant in identifiers else [])
        if not any(mentions(text, name) for name in names):
            problems.append(f"{MODELS}: embedding model {' / '.join(names)} is missing")
    return f"{len(crates)} model crates, {len(local)} local embedding models"


def check_architecture(root: Path, crates: list[Crate], problems: list[str]) -> str:
    text = read(root, ARCHITECTURE)
    rows = table_rows(ARCHITECTURE, text, "Crate", "Published")
    known = {crate.name: crate for crate in crates}
    listed = set()
    for row in rows:
        name, published = code_span(row.get("Crate", "")), row.get("Published", "")
        if name not in known:
            problems.append(f"{ARCHITECTURE}: the table names {name}, which is not a workspace crate")
            continue
        listed.add(name)
        expected = "yes" if known[name].published else "no"
        if published != expected:
            problems.append(f"{ARCHITECTURE}: Published for {name} must be {expected}, not {published!r}")
    for crate in crates:
        if crate.name not in listed:
            problems.append(f"{ARCHITECTURE}: workspace crate {crate.name} is missing from the crate tables")
    counts = re.findall(r"\b(\d+) crates\b", text.split("\n|", 1)[0])
    if len(counts) != 1:
        raise Unreadable(f"{ARCHITECTURE}: expected one 'N crates' above the crate tables, found {len(counts)}")
    if int(counts[0]) != len(crates):
        problems.append(f"{ARCHITECTURE}: the workspace has {len(crates)} crates, not {counts[0]}")
    return f"{len(crates)} workspace crates"


def check_commands(root: Path, problems: list[str]) -> str:
    commands, groups = subcommands(read_rust(root, CLI))
    rows = table_rows(COMMANDS, read(root, COMMANDS), "Subcommand")
    listed = {code_span(row.get("Subcommand", "")) for row in rows}
    for name in sorted(commands - listed):
        problems.append(f"{COMMANDS}: subcommand `{name}` is missing from the subcommand table")
    for name in sorted(listed - commands - groups):
        problems.append(f"{COMMANDS}: the table names `{name}`, which is not a subcommand")
    return f"{len(commands)} subcommands"


def check_routes(root: Path, problems: list[str]) -> str:
    text = read(root, HTTP_API)
    servers: dict[str, list[str]] = {}
    for entry in SERVERS:
        for path in routes(root, entry):
            servers.setdefault(path, []).append(PurePosixPath(entry).parent.name)
    for path in sorted(servers):
        if not documents_route(text, path):
            problems.append(f"{HTTP_API}: route {path} of {' and '.join(servers[path])} is missing")
    return f"{len(servers)} routes"


def check_publishing(root: Path, crates: list[Crate], problems: list[str]) -> str:
    script = re.findall(r"^[ \t]*publish_crate[ \t]+([^\s#]+)", read(root, PUBLISH), re.MULTILINE)
    if not script or not all(re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in script):
        raise Unreadable(f"{PUBLISH}: cannot read the crates given to publish_crate")
    published = {crate.name for crate in crates if crate.published}
    if not published:
        raise Unreadable("Cargo.toml: no published workspace crates found")
    for name in sorted(published - set(script)):
        problems.append(f"{PUBLISH}: {name} is not published, and its manifest has no publish = false")
    for name in sorted(set(script) - published):
        problems.append(f"{PUBLISH}: publishes {name}, which is not a publishable workspace crate")
    for name in sorted({name for name in script if script.count(name) > 1}):
        problems.append(f"{PUBLISH}: publishes {name} more than once")
    counts = re.findall(r"\b(\d+) crates\b", read(root, RELEASE))
    if not counts:
        problems.append(f"{RELEASE}: does not state that {len(published)} crates are published")
    for count in sorted(set(counts)):
        if int(count) != len(published):
            problems.append(f"{RELEASE}: {len(published)} crates are published, not {count}")
    return f"{len(published)} published crates"


def check_release(root: Path, problems: list[str]) -> str:
    version = toml_string("Cargo.toml", toml_table(root, "Cargo.toml", "workspace.package"), "version")
    parts = re.match(r"(\d+\.\d+)\.\d+(?:[-+]|$)", version)
    if parts is None:
        raise Unreadable(f"Cargo.toml: cannot read the version {version!r}")
    notes = f"docs/releases/v{version}.md"
    if not (root / notes).exists():
        problems.append(f"{notes}: the release notes of version {version} are missing")
    elif not read(root, notes).strip():
        problems.append(f"{notes}: the release notes of version {version} are empty")
    total = 0
    for path in PINNED:
        pins = re.findall(
            r'\blattice-embed\s*=\s*(?:\{[^}\n]*\bversion\s*=\s*)?"([^"]+)"', read(root, path)
        )
        if not pins:
            raise Unreadable(f"{path}: no lattice-embed version found")
        total += len(pins)
        for pin in pins:
            if pin != parts.group(1):
                problems.append(f"{path}: lattice-embed must be \"{parts.group(1)}\", not \"{pin}\"")
    return f"version {version} with {total} lattice-embed pins"


def main() -> int:
    parser = argparse.ArgumentParser(description="Check that the documentation names what the code has.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--release", action="store_true", help="also check the release notes and the lattice-embed versions"
    )
    options = parser.parse_args()
    root, problems = options.root, []
    try:
        crates = workspace_crates(root)
        compared = [
            check_models(root, problems),
            check_architecture(root, crates, problems),
            check_commands(root, problems),
            check_routes(root, problems),
            check_publishing(root, crates, problems),
        ]
        if options.release:
            compared.append(check_release(root, problems))
    except Unreadable as error:
        print(f"check-docs-current: {error}", file=sys.stderr)
        return 2
    for problem in problems:
        print(problem)
    if problems:
        return 1
    print(f"check-docs-current: documentation is current: {', '.join(compared)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
