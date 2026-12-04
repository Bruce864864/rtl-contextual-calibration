"""Fetch exact upstream research inputs into an ignored local directory."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import argparse
import json
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / ".research-local" / "upstream"
MANIFEST = ROOT / "data/manifests/upstream_sources.json"


def fetch(item, verify_only):
    repo, path, url, expected = item
    rel = PurePosixPath(path)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Invalid manifest path: {path}")
    destination = SOURCES / repo / rel
    if destination.exists():
        blob = destination.read_bytes()
    elif verify_only:
        raise FileNotFoundError(destination)
    else:
        with urlopen(url, timeout=30) as response:
            blob = response.read()
    if sha256(blob).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {repo}/{path}")
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(blob)


def entries():
    for name, item in json.loads(MANIFEST.read_text())["repositories"].items():
        remote = urlsplit(item["url"])
        if remote.scheme != "https" or remote.hostname != "github.com":
            raise ValueError(f"Unsupported upstream repository: {name}")
        origin = remote.path.strip("/").removesuffix(".git")
        for path, digest in item["file_sha256"].items():
            yield name, path, f"https://raw.githubusercontent.com/{origin}/{item['commit']}/{quote(path)}", digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Verify all listed files locally, without network access")
    args = parser.parse_args()
    jobs = list(entries())
    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(lambda item: fetch(item, args.verify_only), jobs))
    print(f"Verified {len(jobs)} inputs at fixed upstream commits.")


if __name__ == "__main__":
    main()
