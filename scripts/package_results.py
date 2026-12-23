"""Package verified formal reports and visualizations without images, weights or smoke outputs."""
import hashlib
import json
import zipfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    output = root.parent / "fashion-instance-v2-formal-results.zip"
    files = set()
    for path in (root / "results").rglob("*"):
        if path.is_file():
            files.add(path)
    for name in ("heads", "partial"):
        run = root / "runs" / name
        for filename in ("history.jsonl", "run_config.json", "environment.json"):
            files.add(run / filename)
        test = run / "test"
        for filename in ("metrics.json", "per_image_metrics.csv", "predictions_coco.json", "coco_summary.txt"):
            files.add(test / filename)
        files.update((test / "best_cases").glob("*.png"))
        files.update((test / "worst_cases").glob("*.png"))
    files.update(path for path in (root / "examples" / "output_v21").rglob("*") if path.is_file())
    for filename in ("README.md", "docs/VALIDATION.md", "docs/THIRD_PARTY.md"):
        files.add(root / filename)
    files.add(root / "data" / "processed" / "audit" / "category_support.csv")
    missing = [str(path) for path in files if not path.exists()]
    if missing:
        raise FileNotFoundError(missing)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(files):
            archive.write(path, Path("fashion-instance-v2-results") / path.relative_to(root))
    with zipfile.ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"CRC check failed: {bad}")
        count = len(archive.namelist())
    print(json.dumps({"output": str(output), "files": count, "bytes": output.stat().st_size,
                      "sha256": hashlib.sha256(output.read_bytes()).hexdigest(), "crc_check": "passed"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
