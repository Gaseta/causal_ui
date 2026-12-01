"""Structural agreement between two causal graphs.

Accepts TETRAD edge lists (``A --> B``, ``A --- B``, optionally numbered as
py-tetrad writes them: ``1. A --> B``) or DOT files produced by either
discovery engine. Reports the metrics used in the paper's comparison table:
edge counts, shared skeleton, precision/recall against a reference, Jaccard
index and orientation agreement on shared adjacencies.

Usage
-----
    python tests/scenarios/compare_graphs.py OURS REFERENCE [--parents-of NODE ...] [--rename old=new ...]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

_TETRAD = re.compile(r"^(?:\d+\.\s+)?(.+?)\s+(-->|<--|---|o->|<-o|o-o|<->)\s+(.+?)$")
_DOT = re.compile(r'^\s*"(.*?)"\s*->\s*"(.*?)"\s*(\[[^\]]*\])?\s*;?\s*$')


def load_edges(path: Path, rename: dict | None = None) -> dict:
    """Returns ``{frozenset({a, b}): (a, rel, b)}`` with ``<--``/``<-o`` normalised."""
    rename = rename or {}
    text = path.read_text(encoding="utf-8")
    edges: dict = {}
    is_dot = re.search(r"^\s*(strict\s+)?digraph\b", text, re.MULTILINE) is not None
    for line in text.splitlines():
        if is_dot:
            m = _DOT.match(line)
            if not m:
                continue
            a, b, attrs = m.group(1), m.group(2), m.group(3) or ""
            if "dir=none" in attrs or ("arrowtail=none" in attrs and "arrowhead=none" in attrs):
                rel = "---"
            elif "arrowtail=odot" in attrs and "arrowhead=odot" in attrs:
                rel = "o-o"
            elif "arrowtail=odot" in attrs:
                rel = "o->"
            else:
                rel = "-->"
        else:
            m = _TETRAD.match(line.strip())
            if not m:
                continue
            a, rel, b = m.group(1).strip(), m.group(2), m.group(3).strip()
        a, b = rename.get(a, a), rename.get(b, b)
        if rel == "<--":
            a, b, rel = b, a, "-->"
        elif rel == "<-o":
            a, b, rel = b, a, "o->"
        if a != b:
            edges[frozenset({a, b})] = (a, rel, b)
    return edges


def same_orientation(e1: tuple, e2: tuple) -> bool:
    if e1[1] != e2[1]:
        return False
    if e1[1] in {"---", "o-o", "<->"}:
        return True
    return (e1[0], e1[2]) == (e2[0], e2[2])


def compare(ours: dict, ref: dict) -> dict:
    shared = set(ours) & set(ref)
    union = set(ours) | set(ref)
    return {
        "edges_ours": len(ours),
        "edges_reference": len(ref),
        "shared": len(shared),
        "precision": len(shared) / len(ours) if ours else 0.0,
        "recall": len(shared) / len(ref) if ref else 0.0,
        "jaccard": len(shared) / len(union) if union else 0.0,
        "same_orientation": sum(same_orientation(ours[k], ref[k]) for k in shared),
        "shared_edges": sorted((ours[k], ref[k]) for k in shared),
        "only_ours": sorted(ours[k] for k in set(ours) - shared),
        "only_reference": sorted(ref[k] for k in set(ref) - shared),
    }


def parents(edges: dict, node: str) -> list:
    return sorted(a for a, rel, b in edges.values() if b == node and rel == "-->")


def adjacent(edges: dict, node: str) -> list:
    return sorted(n for key in edges if node in key for n in key if n != node)


def _fmt(edge: tuple) -> str:
    return f"{edge[0]} {edge[1]} {edge[2]}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ours", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--parents-of", nargs="*", default=[], help="list directed parents of these nodes in both graphs")
    parser.add_argument("--adjacent-to", nargs="*", default=[], help="list all neighbours of these nodes in both graphs")
    parser.add_argument("--rename", nargs="*", default=[], help="node aliases applied to both graphs, as old=new")
    args = parser.parse_args()

    rename = dict(item.split("=", 1) for item in args.rename)
    ours, ref = load_edges(args.ours, rename), load_edges(args.reference, rename)
    r = compare(ours, ref)

    print(f"Edges (ours)                     {r['edges_ours']}")
    print(f"Edges (reference)                {r['edges_reference']}")
    print(f"Shared adjacencies               {r['shared']}")
    print(f"Skeleton precision (shared/ours) {r['precision']:.2f}")
    print(f"Skeleton recall (shared/ref)     {r['recall']:.2f}")
    print(f"Jaccard                          {r['jaccard']:.2f}")
    print(f"Same orientation on shared       {r['same_orientation']} / {r['shared']}")
    print("\nShared (ours | reference):")
    for mine, theirs in r["shared_edges"]:
        print(f"  {_fmt(mine):<60} | {_fmt(theirs)}")
    print(f"\nOnly in ours ({len(r['only_ours'])}):")
    for e in r["only_ours"]:
        print(f"  {_fmt(e)}")
    print(f"\nOnly in reference ({len(r['only_reference'])}):")
    for e in r["only_reference"]:
        print(f"  {_fmt(e)}")
    for node in args.parents_of:
        print(f"\nParents of {node}: ours={parents(ours, node)}  reference={parents(ref, node)}")
    for node in args.adjacent_to:
        print(f"\nAdjacent to {node}: ours={adjacent(ours, node)}  reference={adjacent(ref, node)}")


if __name__ == "__main__":
    main()
