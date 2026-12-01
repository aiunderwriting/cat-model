"""The testing guide's map lists every test file once (TESTING.md, "Finding a
test"), so a new file is added to the map with it."""

import re
from fnmatch import fnmatchcase
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _map_patterns() -> list[str]:
    text = (_PROJECT_ROOT / "TESTING.md").read_text(encoding="utf-8")
    section = text.split("\n## Finding a test\n", 1)[1].split("\n## ", 1)[0]
    # The table's rows follow its header and rule; names are in the last column.
    rows = [line for line in section.splitlines() if line.startswith("| ")][2:]
    return [
        name for row in rows for name in re.findall(r"`([^`]+)`", row.split("|")[3])
    ]


def test_the_map_lists_every_test_file_once() -> None:
    patterns = _map_patterns()
    files = sorted(
        path.stem.removeprefix("test_")
        for path in (_PROJECT_ROOT / "tests").glob("test_*.py")
    )
    assert files and patterns

    matches = {
        name: [pattern for pattern in patterns if fnmatchcase(name, pattern)]
        for name in files
    }
    unmapped = sorted(name for name, found in matches.items() if not found)
    repeated = {name: found for name, found in matches.items() if len(found) > 1}
    unused = sorted(
        pattern
        for pattern in patterns
        if not any(fnmatchcase(name, pattern) for name in files)
    )
    assert not unmapped, f"add to the map in TESTING.md: {unmapped}"
    assert not repeated, f"listed more than once in TESTING.md: {repeated}"
    assert not unused, f"TESTING.md names no test file: {unused}"
