"""Prepare a fixed, verified ModaNet subset from official annotations and PaperDoll URLs.

The ModaNet repository provides polygon annotations, while PaperDoll provides the
original image index and source URLs. This script never counts failed downloads as
available samples and creates train/val/test only after image validation succeeds.
"""
import argparse
import concurrent.futures
import hashlib
import io
import json
import random
import tarfile
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat


def sha256_file(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
    temporary.replace(path)


def mat_scalar(value):
    array = np.asarray(value).ravel()
    if not array.size:
        return None
    item = array[0]
    if isinstance(item, bytes):
        return item.decode("utf-8", errors="replace")
    if isinstance(item, np.generic):
        return item.item()
    return item


def extract_index(tar_path: Path, output_dir: Path):
    """Extract only the official paperdoll_dataset.mat index, not arbitrary tar paths."""
    with tarfile.open(tar_path, "r:*") as archive:
        members = [m for m in archive.getmembers()
                   if m.isfile() and m.name.endswith("data/paperdoll_dataset.mat")]
        if not members:
            members = [m for m in archive.getmembers()
                       if m.isfile() and m.name.endswith("paperdoll_dataset.mat")]
        if not members:
            raise FileNotFoundError("paperdoll_dataset.mat was not found in the tar archive")
        member = members[0]
        source = archive.extractfile(member)
        if source is None:
            raise OSError(f"Cannot read {member.name}")
        output_path = output_dir / "paperdoll_dataset.mat"
        output_path.write_bytes(source.read())
    return output_path


def read_url_index(mat_path: Path):
    data = loadmat(mat_path)
    if "samples" not in data:
        raise KeyError(f"MAT file keys are {list(data)}; expected 'samples'")
    samples = data["samples"]
    index = {}
    for entry in samples.ravel():
        try:
            sample_id = int(mat_scalar(entry["id"]))
            url = str(mat_scalar(entry["url"])).strip()
        except (KeyError, TypeError, ValueError):
            continue
        if sample_id > 0 and url.startswith(("http://", "https://")):
            index[sample_id] = url
    if not index:
        raise ValueError("No valid sample ID / URL pairs were read from paperdoll_dataset.mat")
    return index


def fetch_image(task, timeout: int):
    """Return a validated image record or a reason for rejection."""
    record, source_url, destination = task
    if destination.exists():
        try:
            payload = destination.read_bytes()
            with Image.open(io.BytesIO(payload)) as image:
                image.load()
                size = image.size
            if list(size) == [record["width"], record["height"]]:
                return "ok", record, source_url, destination, payload, ""
        except Exception:
            pass
        return "invalid", record, source_url, destination, None, "cached file invalid or size mismatch"

    request = urllib.request.Request(
        source_url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; academic-course-research/2.0)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read(20 * 1024 * 1024 + 1)
        if len(payload) > 20 * 1024 * 1024:
            return "invalid", record, source_url, destination, None, "image exceeds 20 MiB"
        with Image.open(io.BytesIO(payload)) as image:
            image.load()
            actual_size = image.size
            image_format = image.format
        if actual_size != (int(record["width"]), int(record["height"])):
            return "invalid", record, source_url, destination, None, (
                f"size mismatch: annotation={record['width']}x{record['height']}, "
                f"actual={actual_size[0]}x{actual_size[1]}"
            )
        if image_format not in {"JPEG", "PNG"}:
            return "invalid", record, source_url, destination, None, f"unexpected format {image_format}"
        return "ok", record, source_url, destination, payload, ""
    except Exception as error:
        return "failed", record, source_url, destination, None, f"{type(error).__name__}: {error}"


def choose_split(remaining, targets):
    available = [split for split in ("train", "val", "test") if remaining[split] > 0]
    if not available:
        return None
    return max(available, key=lambda split: remaining[split] / max(targets[split], 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--paperdoll-tar", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train", type=int, default=1000)
    parser.add_argument("--val", type=int, default=200)
    parser.add_argument("--test", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=20)
    parser.add_argument("--max-attempts", type=int, default=12000)
    parser.add_argument("--allow-partial", action="store_true",
                        help="Write manifest even if requested quotas were not all met")
    args = parser.parse_args()
    if min(args.train, args.val, args.test) <= 0:
        raise ValueError("train/val/test must all be positive")

    annotation_path = args.annotations.resolve()
    tar_path = args.paperdoll_tar.resolve()
    output_dir = args.output_dir.resolve()
    images_dir = output_dir / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    coco = load_json(annotation_path)
    if not coco.get("annotations"):
        raise ValueError("Annotation file has zero annotations; official ModaNet val JSON cannot be used")
    annotations_by_image = Counter(int(a["image_id"]) for a in coco["annotations"])
    records = {
        int(image["id"]): image for image in coco["images"]
        if annotations_by_image[int(image["id"])] > 0
    }
    if not records:
        raise ValueError("No images with instance annotations found")

    index_path = extract_index(tar_path, output_dir)
    url_index = read_url_index(index_path)
    candidate_ids = sorted(set(records) & set(url_index))
    random.Random(args.seed).shuffle(candidate_ids)
    if not candidate_ids:
        raise ValueError("No ModaNet image IDs match the PaperDoll URL index")

    progress_path = output_dir / "download_progress.json"
    if progress_path.exists():
        progress = load_json(progress_path)
        if progress.get("seed") != args.seed or progress.get("targets") != {
            "train": args.train, "val": args.val, "test": args.test
        }:
            raise ValueError("Existing progress uses different seed/targets; choose a new output directory")
    else:
        progress = {
            "version": 1, "seed": args.seed,
            "targets": {"train": args.train, "val": args.val, "test": args.test},
            "records": [], "failed": {}, "attempted": [],
        }
    selected = {int(r["id"]): r for r in progress["records"]}
    attempted = set(int(v) for v in progress["attempted"])
    used_hashes = {r["sha256"]: int(r["id"]) for r in progress["records"]}
    targets = {"train": args.train, "val": args.val, "test": args.test}

    def split_counts():
        return Counter(r["split"] for r in selected.values())

    started = time.perf_counter()
    stop = False
    pending = [image_id for image_id in candidate_ids if image_id not in attempted and image_id not in selected]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(pending), args.workers * 3):
            tasks = []
            for image_id in pending[start:start + args.workers * 3]:
                counts = split_counts()
                remaining = {s: targets[s] - counts[s] for s in targets}
                split = choose_split(remaining, targets)
                if split is None:
                    stop = True
                    break
                if len(attempted) >= args.max_attempts:
                    stop = True
                    break
                source = records[image_id]
                record = {
                    "id": image_id,
                    "file_name": source["file_name"],
                    "width": int(source["width"]),
                    "height": int(source["height"]),
                    "split": split,
                }
                destination = images_dir / source["file_name"]
                tasks.append((record, url_index[image_id], destination))
                attempted.add(image_id)
            if not tasks:
                break
            for status, record, url, destination, payload, reason in pool.map(
                lambda task: fetch_image(task, args.timeout), tasks
            ):
                image_id = int(record["id"])
                if status == "ok" and payload is not None:
                    digest = hashlib.sha256(payload).hexdigest()
                    if digest in used_hashes:
                        progress["failed"][str(image_id)] = f"duplicate of image {used_hashes[digest]}"
                        continue
                    destination.write_bytes(payload)
                    record["source_url"] = url
                    record["sha256"] = digest
                    selected[image_id] = record
                    used_hashes[digest] = image_id
                    progress["failed"].pop(str(image_id), None)
                else:
                    progress["failed"][str(image_id)] = reason or status
            progress["records"] = sorted(selected.values(), key=lambda r: (r["split"], r["id"]))
            progress["attempted"] = sorted(attempted)
            progress["counts"] = dict(split_counts())
            save_json(progress_path, progress)
            print(f"attempted={len(attempted)} success={len(selected)} counts={dict(split_counts())}", flush=True)
            if stop or len(attempted) >= args.max_attempts:
                break

    counts = split_counts()
    complete = all(counts[s] >= targets[s] for s in targets)
    if not complete and not args.allow_partial:
        raise RuntimeError(
            f"Only obtained {dict(counts)} of {targets}. Progress is resumable; "
            "rerun with more attempts or explicitly use --allow-partial for a smoke test."
        )

    annotations_digest = sha256_file(annotation_path)
    manifest = {
        "dataset": "ModaNet 2018 polygon annotations + PaperDoll source images",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "annotation_file": annotation_path.name,
        "annotation_sha256": annotations_digest,
        "paperdoll_index_sha256": sha256_file(index_path),
        "categories": coco["categories"],
        "requested_counts": targets,
        "actual_counts": {split: counts[split] for split in targets},
        "total_images": len(selected),
        "total_instances": sum(annotations_by_image[image_id] for image_id in selected),
        "split_policy": (
            "Custom fixed subset from the official TRAIN annotation file. Candidate IDs were "
            "shuffled once; only successfully downloaded, decoded, dimension-matched, unique "
            "images were admitted. Splits are disjoint. This is NOT the official val leaderboard."
        ),
        "splits": {
            split: sorted((r for r in selected.values() if r["split"] == split), key=lambda r: r["id"])
            for split in ("train", "val", "test")
        },
        "attempted_urls": len(attempted),
        "failed_urls": len(progress["failed"]),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "sources": {
            "annotations": "https://github.com/eBay/modanet",
            "image_index": "http://vision.cs.stonybrook.edu/~kyamagu/paperdoll/data-v1.0.tar",
            "annotation_license": "CC BY-NC 4.0; images retain their original source rights",
        },
    }
    save_json(output_dir / "manifest.json", manifest)
    save_json(output_dir / "failed_downloads.json", progress["failed"])
    print(json.dumps({"complete": complete, "counts": manifest["actual_counts"],
                      "instances": manifest["total_instances"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
