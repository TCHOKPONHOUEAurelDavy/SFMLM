#!/usr/bin/env python3
"""Run Fast3R reconstruction on a recursive image collection."""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

from reconstruct import image_paths, prepare_square_images, save_binary_ply


ROOT = Path(__file__).resolve().parent
FAST3R_ROOT = ROOT / "Fast3R"
sys.path.insert(0, str(FAST3R_ROOT))


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT / "larabanga_mosque_sfm_dataset 2" / "images",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reconstruction" / "larabanga_fast3r_mps.ply",
    )
    parser.add_argument(
        "--model-id",
        default="jedyang97/Fast3R_ViT_Large_512",
    )
    parser.add_argument("--image-size", choices=(224, 512), type=int, default=512)
    parser.add_argument("--confidence-percentile", type=float, default=50.0)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    return parser.parse_args()


def choose_device(requested):
    if requested == "mps" or (
        requested == "auto" and torch.backends.mps.is_available()
    ):
        return torch.device("mps")
    return torch.device("cpu")


def enable_native_attention(model):
    changed = 0
    for module in model.modules():
        if hasattr(module, "attn_implementation"):
            module.attn_implementation = "pytorch_auto"
            changed += 1
    return changed


def main():
    args = arguments()
    paths = image_paths(args.input_dir)
    if args.max_images is not None:
        paths = paths[: args.max_images]
    if len(paths) < 2:
        raise ValueError("Fast3R reconstruction needs at least two images")

    device = choose_device(args.device)
    print("Images: {}".format(len(paths)))
    print("Device: {}".format(device))
    print("Image size: {}".format(args.image_size))

    from fast3r.dust3r.inference_multiview import inference
    from fast3r.dust3r.utils.image import ImgNorm, load_images
    from fast3r.models.fast3r import Fast3R

    print("Loading {}...".format(args.model_id))
    model = Fast3R.from_pretrained(args.model_id)
    changed = enable_native_attention(model)
    print("Enabled native SDPA on {} attention modules".format(changed))
    model = model.eval().to(device)

    if args.image_size == 224:
        prepared = prepare_square_images(paths, args.image_size)
        views = [
            {
                "img": ImgNorm(image)[None],
                "true_shape": np.int32([[args.image_size, args.image_size]]),
                "idx": index,
                "instance": str(index),
            }
            for index, image in enumerate(prepared)
        ]
    else:
        views = load_images(
            [str(path) for path in paths],
            size=args.image_size,
            verbose=False,
        )

    started = time.time()
    output = inference(
        views,
        model,
        device,
        dtype="32",
        verbose=True,
        profiling=False,
    )
    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.time() - started
    print("Inference: {:.1f}s".format(elapsed))

    point_chunks = []
    confidence_chunks = []
    color_chunks = []
    for prediction, view in zip(output["preds"], output["views"]):
        points = prediction["pts3d_in_other_view"][0].numpy()
        confidence = prediction["conf"][0].numpy()
        colors = view["img"][0].permute(1, 2, 0).numpy()
        colors = np.clip(colors * 0.5 + 0.5, 0.0, 1.0)

        point_chunks.append(points.reshape(-1, 3))
        confidence_chunks.append(confidence.reshape(-1))
        color_chunks.append(colors.reshape(-1, 3))

    points = np.concatenate(point_chunks)
    confidence = np.concatenate(confidence_chunks)
    colors = np.concatenate(color_chunks)
    threshold = np.percentile(
        confidence[np.isfinite(confidence)], args.confidence_percentile
    )
    keep = (
        np.isfinite(points).all(axis=1)
        & np.isfinite(confidence)
        & (confidence >= threshold)
    )
    points = points[keep].astype(np.float32)
    colors = np.clip(colors[keep] * 255.0, 0, 255).astype(np.uint8)

    save_binary_ply(args.output, points, colors)
    metadata = args.output.with_suffix(".npz")
    np.savez_compressed(
        metadata,
        model="fast3r",
        model_id=args.model_id,
        image_names=np.array(
            [str(path.relative_to(args.input_dir)) for path in paths]
        ),
        image_size=args.image_size,
        confidence_percentile=args.confidence_percentile,
        confidence_threshold=threshold,
        point_count=len(points),
        inference_seconds=elapsed,
    )
    print("Saved {:,} points to {}".format(len(points), args.output))
    print("Saved run metadata to {}".format(metadata))


if __name__ == "__main__":
    main()
