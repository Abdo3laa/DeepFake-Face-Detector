import argparse
from pathlib import Path

import pandas as pd
import torch
import clip
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

CLASSES = ("real", "fake")
BATCH_SIZE = 32


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract CLIP image embeddings from real/ and fake/ folders."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Dataset directory containing real/ and fake/ subdirectories.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().with_name("face_embeddings_clib_final.csv"),
        help="Output CSV path (default: face_embeddings_clib_final.csv beside this script).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    for label in CLASSES:
        class_dir = dataset_root / label
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expected dataset directory: {class_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    wrote_rows = False
    processed_count = 0
    skipped_count = 0

    for label in CLASSES:
        files = sorted(path for path in (dataset_root / label).iterdir() if path.is_file())
        image_batch = []
        label_batch = []

        def write_batch() -> None:
            nonlocal wrote_rows, processed_count
            if not image_batch:
                return
            tensor = torch.stack(image_batch).to(device)
            with torch.inference_mode():
                embeddings = model.encode_image(tensor).float().cpu().numpy()
            frame = pd.DataFrame(embeddings)
            frame["label"] = label_batch
            frame.to_csv(
                output_path,
                mode="a",
                header=not wrote_rows,
                index=False,
            )
            processed_count += len(image_batch)
            wrote_rows = True
            image_batch.clear()
            label_batch.clear()

        for image_path in tqdm(files, desc=f"Embedding {label}"):
            try:
                with Image.open(image_path) as image:
                    image_batch.append(preprocess(image.convert("RGB")))
                label_batch.append(label)
            except (OSError, UnidentifiedImageError):
                skipped_count += 1
                continue

            if len(image_batch) >= BATCH_SIZE:
                write_batch()

        write_batch()

    if not wrote_rows:
        raise ValueError(f"No readable images found under {dataset_root}.")
    print(f"Saved {processed_count} embeddings to {output_path}")
    if skipped_count:
        print(f"Skipped {skipped_count} unreadable image files.")


if __name__ == "__main__":
    main()
