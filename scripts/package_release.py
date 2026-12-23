"""Build a clean source-only release ZIP; never include data images, venv or runs."""
import hashlib
import json
import zipfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    output = root.parent / "fashion-instance-v2-code.zip"
    files = set()
    for pattern in ("*.py", "fashion_v2/**/*.py", "tests/**/*.py", "scripts/**/*.py"):
        files.update(path for path in root.glob(pattern) if path.is_file())
    for path in (root / "scripts").glob("*.ps1"):
        if path.name != "download_modanet_parallel.ps1":
            files.add(path)
    for name in ("README.md", "requirements.txt", ".gitignore"):
        path = root / name
        if path.exists():
            files.add(path)
    for path in (root / "docs").glob("*.md"):
        files.add(path)
    gui_doc = root / "GUI使用说明.md"
    if gui_doc.exists():
        files.add(gui_doc)
    for path in (root / "data" / "processed" / "audit").glob("*"):
        if path.suffix.lower() in {".json", ".csv"}:
            files.add(path)
    for path in (root / "data").glob("*.md"):
        files.add(path)
    manifest = root / "data" / "processed" / "manifest.json"
    if manifest.exists():
        files.add(manifest)

    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(files):
            relative = path.relative_to(root)
            archive.write(path, Path("fashion-instance-v2") / relative)
    with zipfile.ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"CRC check failed: {bad}")
        names = archive.namelist()
        forbidden = [name for name in names if any(part in {".venv", "runs", "__pycache__", "images", "raw"}
                                                  for part in Path(name).parts)]
        if forbidden:
            raise RuntimeError(f"Forbidden release entries: {forbidden[:10]}")
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    print(json.dumps({"output": str(output), "files": len(files), "bytes": output.stat().st_size,
                      "sha256": digest, "crc_check": "passed"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
