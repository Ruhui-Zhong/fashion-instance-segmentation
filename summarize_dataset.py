import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from fashion_v2.dataset import load_json


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Audit split leakage, files, hashes and category support")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify-hashes", action="store_true")
    args = parser.parse_args()
    manifest = load_json(args.manifest)
    coco = load_json(args.annotations)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if sha256_file(args.annotations) != manifest["annotation_sha256"]:
        raise ValueError("Annotation SHA256 differs from the one used during preparation")

    annotations_by_split = {split: [] for split in manifest["splits"]}
    image_to_split = {}
    errors = []
    for split, records in manifest["splits"].items():
        for record in records:
            image_id = int(record["id"])
            if image_id in image_to_split:
                errors.append(f"image {image_id} occurs in {image_to_split[image_id]} and {split}")
            image_to_split[image_id] = split
            path = args.images / record["file_name"]
            if not path.exists():
                errors.append(f"missing: {path}")
                continue
            with Image.open(path) as image:
                if image.size != (record["width"], record["height"]):
                    errors.append(f"size mismatch: {path}")
            if args.verify_hashes and sha256_file(path) != record["sha256"]:
                errors.append(f"image hash mismatch: {path}")

    for annotation in coco["annotations"]:
        image_id = int(annotation["image_id"])
        if image_id in image_to_split:
            annotations_by_split[image_to_split[image_id]].append(annotation)
    if errors:
        raise ValueError("Dataset audit failed:\n" + "\n".join(errors[:50]))

    categories = {int(c["id"]): c["name"] for c in manifest["categories"]}
    rows = []
    report = {"total_images": len(image_to_split), "splits": {}, "leakage_check": "passed",
              "hash_verification": args.verify_hashes}
    for split, records in manifest["splits"].items():
        instance_counts = Counter(int(a["category_id"]) for a in annotations_by_split[split])
        image_counts = Counter()
        by_image = {}
        for annotation in annotations_by_split[split]:
            by_image.setdefault(int(annotation["image_id"]), set()).add(int(annotation["category_id"]))
        for labels in by_image.values():
            image_counts.update(labels)
        split_report = {"images": len(records), "instances": len(annotations_by_split[split]),
                        "categories": {}}
        for category_id, name in categories.items():
            values = {"instances": instance_counts[category_id], "images": image_counts[category_id]}
            split_report["categories"][str(category_id)] = {"name": name, **values}
            rows.append({"split": split, "category_id": category_id, "category": name, **values})
        report["splits"][split] = split_report
    with (args.output_dir / "dataset_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    with (args.output_dir / "category_support.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", "category_id", "category", "instances", "images"])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({split: {"images": values["images"], "instances": values["instances"]}
                      for split, values in report["splits"].items()}, indent=2))


if __name__ == "__main__":
    main()
