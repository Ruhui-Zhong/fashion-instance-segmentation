"""Create a fixed ModaNet train/val/test subset directly from a local image ZIP.

This path avoids relying on expired Chictopia URLs. The annotation remains the
official eBay training JSON; the archive is only an image-source mirror. Every
selected image is decoded and checked against its annotation dimensions.
"""
import argparse
import hashlib
import io
import json
import random
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from PIL import Image

from prepare_data import choose_split, load_json, save_json, sha256_file

ARCHIVE_URL = "https://github.com/cad0p/maskrcnn-modanet/releases/download/v0.9/images.zip"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--image-archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train", type=int, default=1000)
    parser.add_argument("--val", type=int, default=200)
    parser.add_argument("--test", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--skip-archive-hash", action="store_true")
    args = parser.parse_args()
    if min(args.train, args.val, args.test) <= 0:
        raise ValueError("train/val/test must all be positive")

    annotation_path = args.annotations.resolve()
    archive_path = args.image_archive.resolve()
    output_dir = args.output_dir.resolve()
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    coco = load_json(annotation_path)
    if not coco.get("annotations"):
        raise ValueError("Zero-annotation JSON cannot be used for local evaluation")
    instance_counts = Counter(int(a["image_id"]) for a in coco["annotations"])
    records = {int(image["id"]): image for image in coco["images"]
               if instance_counts[int(image["id"])] > 0}
    targets = {"train": args.train, "val": args.val, "test": args.test}
    started = time.perf_counter()

    with zipfile.ZipFile(archive_path) as archive:
        members = {}
        for info in archive.infolist():
            if info.is_dir():
                continue
            basename = PurePosixPath(info.filename).name
            if basename.lower().endswith((".jpg", ".jpeg", ".png")):
                if basename in members:
                    raise ValueError(f"Duplicate archive basename: {basename}")
                members[basename] = info
        candidates = [image_id for image_id, image in records.items() if image["file_name"] in members]
        random.Random(args.seed).shuffle(candidates)
        if not candidates:
            sample_names = list(members)[:5]
            raise ValueError(f"No annotation filenames match archive entries; examples={sample_names}")

        selected = []
        used_hashes = {}
        failures = {}
        for image_id in candidates:
            counts = Counter(record["split"] for record in selected)
            remaining = {split: targets[split] - counts[split] for split in targets}
            split = choose_split(remaining, targets)
            if split is None:
                break
            source = records[image_id]
            info = members[source["file_name"]]
            try:
                payload = archive.read(info)
                with Image.open(io.BytesIO(payload)) as image:
                    image.load()
                    actual_size = image.size
                if actual_size != (int(source["width"]), int(source["height"])):
                    raise ValueError(f"size mismatch: expected {source['width']}x{source['height']}, got {actual_size}")
                digest = hashlib.sha256(payload).hexdigest()
                if digest in used_hashes:
                    raise ValueError(f"duplicate image content with ID {used_hashes[digest]}")
                destination = images_dir / source["file_name"]
                destination.write_bytes(payload)
                selected.append({
                    "id": image_id, "file_name": source["file_name"],
                    "width": int(source["width"]), "height": int(source["height"]),
                    "split": split, "sha256": digest,
                    "archive_member": info.filename,
                })
                used_hashes[digest] = image_id
            except Exception as error:
                failures[str(image_id)] = f"{type(error).__name__}: {error}"
            if len(selected) % 100 == 0 and selected:
                print(f"selected={len(selected)} counts={dict(Counter(r['split'] for r in selected))}", flush=True)

    counts = Counter(record["split"] for record in selected)
    complete = all(counts[split] == targets[split] for split in targets)
    if not complete and not args.allow_partial:
        raise RuntimeError(f"Archive yielded only {dict(counts)} of {targets}; failures={len(failures)}")
    manifest = {
        "dataset": "ModaNet 2018 official polygon annotations + mirrored PaperDoll images",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "annotation_file": annotation_path.name,
        "annotation_sha256": sha256_file(annotation_path),
        "image_archive_name": archive_path.name,
        "image_archive_bytes": archive_path.stat().st_size,
        "image_archive_sha256": None if args.skip_archive_hash else sha256_file(archive_path),
        "categories": coco["categories"],
        "requested_counts": targets,
        "actual_counts": {split: counts[split] for split in targets},
        "total_images": len(selected),
        "total_instances": sum(instance_counts[int(record["id"])] for record in selected),
        "split_policy": (
            "Custom fixed subset from the official TRAIN annotation file. Candidate IDs were "
            "shuffled once; only archive-present, decodable, dimension-matched, unique images "
            "were admitted. Splits are disjoint. This is NOT the official val leaderboard."
        ),
        "splits": {split: sorted((r for r in selected if r["split"] == split), key=lambda r: r["id"])
                   for split in ("train", "val", "test")},
        "failed_candidates": len(failures),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "sources": {
            "annotations": "https://github.com/eBay/modanet",
            "image_archive": ARCHIVE_URL,
            "original_images": "PaperDoll / Chictopia; original image rights remain with their owners",
            "annotation_license": "CC BY-NC 4.0; non-commercial research use",
        },
    }
    save_json(output_dir / "manifest.json", manifest)
    save_json(output_dir / "failed_candidates.json", failures)
    print(json.dumps({"complete": complete, "counts": manifest["actual_counts"],
                      "instances": manifest["total_instances"],
                      "archive_images": len(members)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
