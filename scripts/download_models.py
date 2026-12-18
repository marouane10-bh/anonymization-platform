#!/usr/bin/env python3
"""Download the model weights declared in models/manifest.yaml and verify their SHA-256."""

import argparse
import os
import sys
import urllib.request

from app.core.config import Settings
from app.detection.model_store import load_manifest, sha256_file


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", action="store_true", help="also the models of mlops/")
    sections = ["models", *(["evaluation_models"] if parser.parse_args().evaluation else [])]
    models_dir = Settings().models_dir
    failed = False
    entries = {k: v for s in sections for k, v in load_manifest(models_dir, s).items()}
    for name, entry in entries.items():
        target = models_dir / entry.file
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and sha256_file(target) == entry.sha256:
            print(f"{name}: already present")
            continue
        if not entry.url.startswith("https://"):
            print(f"{name}: refused, the URL is not HTTPS", file=sys.stderr)
            failed = True
            continue
        partial = target.with_suffix(".part")
        try:
            with (
                urllib.request.urlopen(entry.url, timeout=60) as response,  # noqa: S310
                partial.open("wb") as out,
            ):
                while chunk := response.read(1 << 20):
                    out.write(chunk)
            if sha256_file(partial) != entry.sha256:
                raise ValueError("SHA-256 mismatch")
            os.replace(partial, target)
            print(f"{name}: downloaded and verified ({entry.license})")
        except (OSError, ValueError) as exc:
            print(f"{name}: failed ({exc})", file=sys.stderr)
            failed = True
        finally:
            partial.unlink(missing_ok=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
