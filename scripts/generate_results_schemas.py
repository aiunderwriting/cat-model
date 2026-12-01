"""Write the JSON Schema documents of results.json and its diagnostics file.

The documents are generated from the results contracts
(``catmodel.contracts.results``) and committed under ``contracts/results/``.
``tests/test_results_schema.py`` fails until they are written again after a
contract changes:

    uv run python scripts/generate_results_schemas.py

The script takes no arguments and replaces the committed documents.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

from catmodel.contracts.results_schema import write_results_schemas

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "contracts" / "results"


def main(argv: Sequence[str] | None = None) -> int:
    # Parsing comes first, so --help and a stray argument exit before a write.
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.parse_args(argv)
    for path in write_results_schemas(DIRECTORY):
        print(path.relative_to(ROOT).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
