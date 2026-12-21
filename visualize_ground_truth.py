import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from fashion_v2.dataset import ModaNetDataset
from fashion_v2.visualize import get_font, render_instances


def main():
    parser = argparse.ArgumentParser(description="Render real ground-truth masks for visual data inspection")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset = ModaNetDataset(args.images, args.annotations, args.manifest, args.split, train=False)
    indices = random.Random(args.seed).sample(range(len(dataset)), min(args.count, len(dataset)))
    cells = []
    for index in indices:
        image, target = dataset[index]
        image_id = int(target["image_id"].item())
        rendered = render_instances(image, target, dataset.category_names, ground_truth=True)
        contained = ImageOps.contain(rendered, (360, 420))
        cell = Image.new("RGB", (380, 465), "white")
        cell.paste(contained, ((380 - contained.width) // 2, 35))
        labels = sorted({dataset.category_names[int(v)] for v in target["labels"]})
        ImageDraw.Draw(cell).text((8, 8), f"ID {image_id} | {', '.join(labels)}", fill="black", font=get_font(12))
        cells.append(cell)
    columns = 3
    rows = (len(cells) + columns - 1) // columns
    montage = Image.new("RGB", (columns * 380, rows * 465), (235, 235, 235))
    for index, cell in enumerate(cells):
        montage.paste(cell, ((index % columns) * 380, (index // columns) * 465))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    montage.save(args.output)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
