"""Check tracked paths and every local Git object for release-sensitive content."""
from pathlib import Path, PurePosixPath
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_METADATA = b"archive" + b"@" + b"invalid.example"
CHECKS = (
    ("API secret", re.compile(rb"\bsk-(?:(?:proj|svcacct|live|test)-)?[A-Za-z0-9_-]{20,}")),
    ("GitHub token", re.compile(rb"\b(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}")),
    ("AWS access key", re.compile(rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")),
    ("private key", re.compile(rb"-{5}BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-{5}")),
    ("bearer value", re.compile(rb"\bBearer[ \t]+[A-Za-z0-9._-]{25,}", re.I)),
    ("local path", re.compile(rb"(?<![A-Za-z0-9])/(?:workspace|home|mnt/data)/[A-Za-z0-9._-]+")),
    ("email", re.compile(rb"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
)
BLOCKED_PARTS = {".research-local", "__pycache__", "raw_responses", ".venv", "attempts", "historical_handoffs"}


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def check_path(path):
    parts = set(PurePosixPath(path).parts)
    name = PurePosixPath(path).name
    if (parts & BLOCKED_PARTS or name.startswith(".env")
            or name.endswith((".key", ".pem", ".p12", ".zip", ".pptx"))):
        raise ValueError(f"Blocked staged or historical path: {path}")


def inspect(blob, label):
    for finding, pattern in CHECKS:
        if pattern.search(blob):
            raise ValueError(f"{finding} detected in {label}")


def main():
    paths = git("ls-files", "-z").decode().strip("\0").split("\0")
    for path in paths:
        check_path(path)
        if not (ROOT / path).is_file() or (ROOT / path).is_symlink():
            raise ValueError(f"Tracked entry must be a regular file: {path}")
        inspect((ROOT / path).read_bytes(), path)

    blobs = git("cat-file", "--batch-all-objects", "--batch-check=%(objectname) %(objecttype)").decode().splitlines()
    for line in blobs:
        oid, kind = line.split()
        if kind == "tree":
            for value in git("ls-tree", "--name-only", "-z", oid).decode().strip("\0").split("\0"):
                check_path(value)
        elif kind in {"blob", "tag", "commit"}:
            content = git("cat-file", kind, oid)
            if kind in {"tag", "commit"}:
                content = content.replace(SYNTHETIC_METADATA, b"")
            inspect(content, f"{kind} {oid}")
    print(f"Scanned {len(paths)} tracked files and {len(blobs)} Git objects without reporting secret values.")


if __name__ == "__main__":
    main()
