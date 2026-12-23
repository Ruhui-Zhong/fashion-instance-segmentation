"""Build the V2.1 source + verified formal-results delivery, excluding data and weights."""
import hashlib
import json
import zipfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    output = root.parent / "fashion-instance-v2_2-ablation.zip"
    files = set()
    for pattern in ("*.py", "fashion_v2/**/*.py", "tests/**/*.py", "scripts/**/*.py"):
        files.update(path for path in root.glob(pattern) if path.is_file())
    for path in (root / "scripts").glob("*.ps1"):
        if path.name != "download_modanet_parallel.ps1":
            files.add(path)
    for name in ("README.md", "requirements.txt", ".gitignore"):
        files.add(root / name)
    for path in (root / "docs").glob("*.md"):
        files.add(path)
    for path in (root / "data").glob("*.md"):
        files.add(path)
    files.add(root / "data" / "processed" / "manifest.json")
    for path in (root / "data" / "processed" / "audit").glob("*"):
        if path.suffix.lower() in {".json", ".csv"}:
            files.add(path)
    for path in (root / "results").rglob("*"):
        if path.is_file():
            files.add(path)
    for name in ("heads", "partial", "v21_augmented", "ab8_base", "ab8_scale", "ab8_color", "ab8_both", "ab16_base"):
        run = root / "runs" / name
        for filename in ("history.jsonl", "run_config.json", "environment.json"):
            files.add(run / filename)
        test = run / "test"
        for filename in ("metrics.json", "per_image_metrics.csv", "predictions_coco.json", "coco_summary.txt"):
            files.add(test / filename)
        files.update((test / "best_cases").glob("*.png"))
        files.update((test / "worst_cases").glob("*.png"))
    files.update(path for path in (root / "examples" / "output_v21").rglob("*") if path.is_file())

    missing = [str(path) for path in sorted(files) if not path.exists()]
    if missing:
        raise FileNotFoundError(missing)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(files):
            archive.write(path, Path("fashion-instance-v2_2") / path.relative_to(root))
    with zipfile.ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"CRC check failed: {bad}")
        names = archive.namelist()
        forbidden = [name for name in names if any(
            part in {".venv", "__pycache__", "smoke", "smoke_v21", "raw", "images"}
            for part in Path(name).parts
        )]
        if forbidden:
            raise RuntimeError(f"Forbidden entries: {forbidden[:10]}")
        count = len(names)
    print(json.dumps({"output": str(output), "files": count, "bytes": output.stat().st_size,
                      "sha256": hashlib.sha256(output.read_bytes()).hexdigest(), "crc_check": "passed"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
