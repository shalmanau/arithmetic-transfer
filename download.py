"""Download only explicitly requested checkpoints. Pin immutable revisions and check SHA-256 for LFS."""

from pathlib import Path
import json, sys, hashlib, urllib.request


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(key):
    if key == "words":
        for name, path, digest in [
            (
                "raw_multi",
                "data/mawps-asdiv-a_svamp/train.csv",
                "c761cdc6390a67a285c6c346a2931f61bc8f47430eceaeb123cc3d0263efa821",
            ),
            (
                "raw_svamp",
                "SVAMP.json",
                "5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e",
            ),
        ]:
            target = Path(name)
            if not target.is_file():
                data = urllib.request.urlopen(
                    "https://raw.githubusercontent.com/arkilpatel/SVAMP/main/" + path,
                    timeout=60,
                ).read()
                assert hashlib.sha256(data).hexdigest() == digest
                target.write_bytes(data)
            assert sha(target) == digest
        return
    from huggingface_hub import hf_hub_download

    files = json.loads(Path("checkpoints.json").read_text())
    model = files[key]
    folder = Path("models") / key
    for name, digest in model["files"].items():
        target = folder / name
        if not target.is_file():
            hf_hub_download(
                repo_id=model["repo"],
                revision=model["rev"],
                filename=name,
                local_dir=str(folder),
            )
        if digest and sha(target) != digest:
            raise ValueError("SHA-256 mismatch: " + name)
        print(target, target.stat().st_size)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        get(key)
