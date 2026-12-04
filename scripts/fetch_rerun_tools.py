"""Prepare pinned Icarus binaries and the tokenizer cache in the ignored local workspace."""
from hashlib import sha1, sha256
from io import BytesIO
import json
from pathlib import Path
import platform
import subprocess
import tarfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".research-local"


def verified(url, digest):
    with urlopen(url, timeout=45) as response:
        data = response.read()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {url}")
    return data


def main():
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise SystemExit("The pinned Debian simulator packages require x86_64 Linux.")
    tools = json.loads((ROOT / "configs/rerun_tools.json").read_text())
    source = json.loads((ROOT / "data/manifests/upstream_sources.json").read_text())
    for version, package in tools["icarus_packages_amd64"].items():
        directory = LOCAL / "tools"
        directory.mkdir(parents=True, exist_ok=True)
        archive = directory / package["url"].rsplit("/", 1)[-1]
        blob = archive.read_bytes() if archive.is_file() else verified(package["url"], package["sha256"])
        if sha256(blob).hexdigest() != package["sha256"]:
            raise ValueError(f"Existing package digest differs: {archive.name}")
        if not archive.is_file():
            archive.write_bytes(blob)
        subprocess.run(["dpkg-deb", "-x", archive, directory / ("icarus" + version)], check=True)
    encoding = source["o200k_base"]
    blob = verified(encoding["source_npm"], tools["tokenizer"]["npm_tarball_sha256"])
    with tarfile.open(fileobj=BytesIO(blob)) as archive:
        member = archive.extractfile("package/encoders/o200k_base.json")
        encoded = json.load(member)["bpe_ranks"]
    # The npm representation stores consecutive ranks in blocks prefixed by '! <rank>'.
    tokens = {}
    for block in encoded.split("! ")[1:]:
        offset, *ranks = block.split()
        for i, token in enumerate(ranks, int(offset)):
            if i in tokens:
                raise ValueError("Overlapping tokenizer rank ranges")
            tokens[i] = token
    data = "".join(f"{token} {i}\n" for i, token in sorted(tokens.items())).encode()
    if sha256(data).hexdigest() != encoding["expected_sha256"]:
        raise ValueError("Decoded merge table differs from the historical encoding")
    cache = LOCAL / "tokenizer"
    cache.mkdir(parents=True, exist_ok=True)
    cache_key = sha1(tools["tokenizer"]["encoding_url"].encode()).hexdigest()
    (cache / cache_key).write_bytes(data)
    print("Verified Icarus Verilog 11.0 and 12.0 packages and the o200k_base tokenizer cache.")


if __name__ == "__main__":
    main()
