"""RAG_Foundry local retrieval inspector for plain text and Markdown."""

import argparse
import json
from pathlib import Path

from serviette.server.bm25 import Bm25Index


def passages(root: Path):
    """Split on blank lines and retain one-based source locations."""
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".md", ".txt"} or path.is_symlink() or not path.is_file():
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        start = 0
        for i, line in enumerate([*lines, ""]):
            if line.strip():
                continue
            if i > start:
                yield {
                    "text": "\n".join(lines[start:i]),
                    "metadata": {
                        "path": path.relative_to(root).as_posix(),
                        "line": start + 1,
                    },
                }
            start = i + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--corpus", type=Path, default=Path(__file__).parent / "demo" / "corpus")
    parser.add_argument("-k", type=int, default=3)
    args = parser.parse_args()
    if not args.corpus.is_dir() or args.k < 1 or not args.query.strip():
        parser.error("Provide a directory, positive k and nonempty query")
    try:
        hits = list(passages(args.corpus))
    except (OSError, UnicodeError) as exc:
        parser.error(str(exc))
    if not hits:
        parser.error("No UTF-8 Markdown or text passages found")
    index = Bm25Index(hits, False)
    print(json.dumps(index.explain(args.query, args.k), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
