"""The :8080 settings button must load the same script with or without gzip."""

import gzip
from pathlib import Path
import re


def test_settings_assets():
    static = Path(__file__).parent / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    script = (static / "myview.js").read_text(encoding="utf-8")
    # aiohttp can serve this sibling even when the URL has a new ?v= value.
    with gzip.open(static / "myview.js.gz", "rt", encoding="utf-8") as packed:
        assert packed.read() == script, "Regenerate myview.js.gz after changing myview.js"
    ids = set(re.findall(r'\bid="([^"]+)"', html))
    missing = set(re.findall(r'\$\("([^"]+)"\)', script)) - ids
    assert not missing, f"Missing settings elements: {sorted(missing)}"


if __name__ == "__main__":
    test_settings_assets()
