"""Build a win64 release from staged Git blobs, including ReaPack checksums.

Run at the repo root after staging runtime changes and bumping the Lua version:
    python dev/package_release.py OUTPUT_DIR "Release notes for ReaPack"
Stage index.xml, commit, then publish that commit and its matching vX.Y.Z tag.
Keep the previous versions in the index for ReaPack's version picker.
"""
import argparse
import hashlib
import re
import subprocess
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from zipfile import ZIP_DEFLATED, ZipFile

ACTION = "Detect beat BPM and set project tempo.lua"
BASE = "https://raw.githubusercontent.com/mrrepac/reaperautobpm"


def staged_files():
    names = [ACTION, "engine", "README.md", "THIRD_PARTY_NOTICES.md"]
    listing = subprocess.check_output(["git", "ls-files", "-s", "-z", "--", *names])
    with subprocess.Popen(["git", "cat-file", "--batch"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as git:
        for entry in listing.split(b"\0"):
            if not entry:
                continue
            info, path = entry.split(b"\t", 1)
            oid = info.split()[1]
            git.stdin.write(oid + b"\n")
            git.stdin.flush()
            actual, kind, length = git.stdout.readline().split()
            if actual != oid or kind != b"blob":
                raise ValueError(path)
            data = git.stdout.read(int(length))
            if git.stdout.read(1) != b"\n" or data.startswith(b"version https://git-lfs"):
                raise ValueError(path)
            # PyInstaller includes a zero-byte pip marker with no runtime use.
            if not data and path.endswith(b".dist-info/REQUESTED"):
                continue
            yield path.decode("utf8"), data
        git.stdin.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("notes")
    args = parser.parse_args()
    files = dict(staged_files())
    for path in ("engine/deeptemp_k16.onnx", "engine/launch_engine.ps1",
                 "engine/run_engine.ps1", "engine/tempocnn_engine/tempocnn_engine.exe",
                 "engine/tempocnn_engine/_internal/base_library.zip"):
        if not files.get(path):
            raise ValueError(f"Missing {path}")
    ver = re.search(rb"(?m)^-- @version (\d+\.\d+\.\d+)\s*$", files[ACTION])[1].decode()
    index = Path("index.xml")
    if index.exists():
        root = ET.parse(index).getroot()
        package = root.find("category/reapack")
        if package.get("name") != ACTION or package.find(f"version[@name='{ver}']") is not None:
            raise ValueError("Unexpected package or version already indexed")
    else:
        root = ET.Element("index", version="1", name="ReaperAutoBPM")
        category = ET.SubElement(root, "category", name="Tempo")
        package = ET.SubElement(category, "reapack", name=ACTION, type="script",
                                desc="TempoCNN - Detect beat BPM, key and set project tempo")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    version = ET.SubElement(package, "version", name=ver, author="reaperplug", time=now)
    ET.SubElement(version, "changelog").text = args.notes
    args.output.mkdir(exist_ok=True, parents=True)
    archive = args.output / f"ReaperAutoBPM-v{ver}-win64.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as out:
        for path, data in files.items():
            source = ET.SubElement(version, "source", platform="win64",
                                   hash="1220" + hashlib.sha256(data).hexdigest())
            if path == ACTION:
                source.set("main", "main")
            else:
                source.set("file", path)
            source.text = f"{BASE}/v{ver}/{quote(path)}"
            out.writestr(path, data)
    ET.indent(root)
    ET.ElementTree(root).write(index, encoding="utf-8", xml_declaration=True)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(".zip.sha256").write_bytes(f"{digest}  {archive.name}\n".encode())
    print(archive, len(files), "files", digest)


if __name__ == "__main__":
    main()
