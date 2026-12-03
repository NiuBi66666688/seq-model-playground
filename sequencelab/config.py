"""Config loading with a stdlib-only fallback parser.

The project rule is "standard library + numpy/pandas/scikit-learn".  PyYAML is
none of those, so configs are parsed by a 90-line parser for the subset of YAML
this project actually uses:

    key: value            nested maps by indentation
    key: [a, b, c]        inline lists
    key:                  block lists of maps ("- id: x" + indented keys)
    # comments, true/false/null, ints, floats

tests/test_config.py asserts this parser produces *exactly* the same dict as
PyYAML on configs/demo.yaml, so the fallback cannot silently drift.
"""
from __future__ import annotations

import io
import json
import os

__all__ = ["load_config", "parse_minimal_yaml"]


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    try:
        import yaml  # optional

        return yaml.safe_load(text)
    except ImportError:
        return parse_minimal_yaml(text)


def _scalar(tok: str):
    tok = tok.strip()
    if tok == "" or tok in ("null", "~", "None"):
        return None
    if tok in ("true", "True", "yes"):
        return True
    if tok in ("false", "False", "no"):
        return False
    if tok.startswith("[") and tok.endswith("]"):
        inner = tok[1:-1].strip()
        if not inner:
            return []
        return [_scalar(part) for part in inner.split(",")]
    if (tok.startswith('"') and tok.endswith('"')) or (tok.startswith("'") and tok.endswith("'")):
        return tok[1:-1]
    try:
        return int(tok)
    except ValueError:
        pass
    try:
        return float(tok)
    except ValueError:
        pass
    return tok


def _strip_comment(line: str) -> str:
    out = []
    quote = None
    for ch in line:
        if quote:
            out.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "\"'":
            quote = ch
            out.append(ch)
            continue
        if ch == "#":
            break
        out.append(ch)
    return "".join(out).rstrip()


def parse_minimal_yaml(text: str) -> dict:
    lines: list[tuple[int, str]] = []
    for raw in text.splitlines():
        line = _strip_comment(raw)
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        lines.append((indent, line.strip()))
    value, idx = _parse_block(lines, 0, lines[0][0] if lines else 0)
    if idx != len(lines):
        raise ValueError("trailing content at line %d" % idx)
    return value


def _parse_block(lines, i, indent):
    if i < len(lines) and lines[i][1].startswith("- "):
        return _parse_list(lines, i, indent)
    return _parse_map(lines, i, indent)


def _parse_map(lines, i, indent, seed: dict | None = None):
    out: dict = {} if seed is None else seed
    while i < len(lines):
        ind, content = lines[i]
        if ind < indent:
            break
        if ind > indent:
            raise ValueError("unexpected indent: %r" % content)
        if content.startswith("- "):
            break
        key, sep, rest = content.partition(":")
        if not sep:
            raise ValueError("expected 'key: value', got %r" % content)
        key = key.strip()
        rest = rest.strip()
        if rest == "":
            if i + 1 < len(lines) and lines[i + 1][0] > ind:
                out[key], i = _parse_block(lines, i + 1, lines[i + 1][0])
            elif i + 1 < len(lines) and lines[i + 1][0] == ind and lines[i + 1][1].startswith("- "):
                out[key], i = _parse_list(lines, i + 1, ind)
            else:
                out[key] = None
                i += 1
        else:
            out[key] = _scalar(rest)
            i += 1
    return out, i


def _parse_list(lines, i, indent):
    out: list = []
    while i < len(lines):
        ind, content = lines[i]
        if ind != indent or not content.startswith("- "):
            break
        item = content[2:].strip()
        if ":" in item and not item.startswith("[") and not item.startswith('"'):
            key, _sep, rest = item.partition(":")
            entry = {}
            if rest.strip() == "":
                i += 1
                if i < len(lines) and lines[i][0] > indent:
                    entry[key.strip()], i = _parse_block(lines, i, lines[i][0])
            else:
                entry[key.strip()] = _scalar(rest)
                i += 1
            if i < len(lines) and lines[i][0] > indent:
                more, i = _parse_map(lines, i, lines[i][0], seed=entry)
                entry = more
            out.append(entry)
        else:
            out.append(_scalar(item))
            i += 1
    return out, i
