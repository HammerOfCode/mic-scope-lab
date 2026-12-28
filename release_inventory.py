"""Generate a build and native-binary inventory for one Mic Scope candidate."""

import hashlib
from importlib.metadata import distributions
import json
from pathlib import Path
import sys

import pefile
from PyInstaller.archive.readers import CArchiveReader


def native_version(data):
    image = pefile.PE(data=data, fast_load=True)
    image.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_RESOURCE"]])
    for info in getattr(image, "VS_FIXEDFILEINFO", []):
        parts = (info.FileVersionMS >> 16, info.FileVersionMS & 65535,
                 info.FileVersionLS >> 16, info.FileVersionLS & 65535)
        return ".".join(map(str, parts))
    return None


def create_inventory(executable, source, version):
    archive = CArchiveReader(str(executable))
    components = []
    for package in sorted(distributions(), key=lambda item: item.metadata["Name"].lower()):
        components.append({
            "type": "library", "name": package.metadata["Name"], "version": package.version,
            "properties": [{"name": "mic-scope:evidence", "value": "installed in locked build environment"}],
        })
    for name in sorted(archive.toc):
        if not name.lower().endswith((".dll", ".pyd", ".tflite")):
            continue
        data = archive.extract(name)
        component = {
            "type": "file", "name": name.replace("\\", "/"),
            "hashes": [{"alg": "SHA-256", "content": hashlib.sha256(data).hexdigest()}],
            "properties": [{"name": "mic-scope:evidence", "value": "embedded in executable"}],
        }
        if name.lower().endswith((".dll", ".pyd")) and (native := native_version(data)):
            component["version"] = native
        components.append(component)
    with executable.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with (source / "release-requirements.lock").open("rb") as stream:
        lock_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "bomFormat": "CycloneDX", "specVersion": "1.6", "version": 1,
        "metadata": {"component": {
            "type": "application", "name": "Mic Scope", "version": version,
            "hashes": [{"alg": "SHA-256", "content": digest}],
            "properties": [
                {"name": "mic-scope:build-python", "value": sys.version.split()[0]},
                {"name": "mic-scope:requirements-sha256", "value": lock_digest},
            ],
        }},
        "components": components,
    }


if __name__ == "__main__":
    executable, source, version = sys.argv[1:]
    executable = Path(executable)
    inventory = create_inventory(executable, Path(source), version)
    executable.with_suffix(".cdx.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
