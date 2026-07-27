# SFMLM — Larabanga Mosque 3D Reconstruction

This project reconstructs a colored 3D point cloud of the Larabanga Mosque from
overlapping photographs. It supports three feed-forward reconstruction models:

- [VGGT](https://github.com/facebookresearch/vggt)
- [Depth Anything 3 (DA3)](https://github.com/ByteDance-Seed/Depth-Anything-3)
- [Fast3R](https://github.com/facebookresearch/fast3r)

The scripts recursively discover images, so every supported image inside every
subfolder of the selected input directory is used.

> This setup was tested on an Apple Silicon Mac using PyTorch MPS. Fast3R at its
> native 512-pixel resolution can require much more memory than a MacBook can
> provide. Start with 224 pixels.

## Repository contents

```text
SFMLM/
├── reconstruct.py             # VGGT and DA3 reconstruction
├── reconstruct_fast3r.py      # Fast3R reconstruction
├── reconstruct_vggt_mps.py    # compatibility entry point
├── open3d_run.py              # Open3D viewer example
├── larabanga_mosque_sfm_dataset 2/
│   └── images/                # local images; not committed to Git
└── reconstruction/            # generated files; not committed to Git
```

Models, model weights, virtual environments, source photographs, and generated
reconstructions are intentionally excluded by `.gitignore`.

## 1. System requirements

- macOS on Apple Silicon (M1, M2, M3, or M4)
- Python 3.10 or 3.11
- Git
- At least 16 GB RAM; more is recommended for large image collections
- Internet access for cloning model repositories and downloading weights

Check the installed tools:

```bash
git --version
python3 --version
```

On a CUDA workstation, the scripts will need small device-option changes because
their command-line device choices currently target MPS and CPU.

## 2. Clone this project

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/SFMLM.git
cd SFMLM
```

Replace the URL with the final URL of this repository.

## 3. Create and activate the virtual environment

From the `SFMLM` directory:

```bash
python3 -m venv .venv-vggt
source .venv-vggt/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

The environment must be activated again whenever a new Terminal window is
opened:

```bash
cd /path/to/SFMLM
source .venv-vggt/bin/activate
```

## 4. Clone the model source code

The scripts expect these exact directory names:

```bash
git clone https://github.com/AIGeeksGroup/Lite3R.git Lite3R
git clone https://github.com/facebookresearch/fast3r.git Fast3R
```

The upstream repositories remain separate and are not committed into SFMLM.

## 5. Install the Python dependencies

Install the common runtime packages:

```bash
python -m pip install \
  "numpy<2" \
  torch torchvision \
  Pillow einops safetensors huggingface-hub \
  scipy opencv-python open3d trimesh \
  omegaconf e3nn evo plyfile pillow-heif \
  roma scikit-image
```

Install VGGT, DA3, and Fast3R in editable mode without replacing the Apple
Silicon PyTorch installation:

```bash
python -m pip install --no-deps -e Lite3R/model_VGGT/Original
python -m pip install --no-deps -e Lite3R/model_DA3-Large/Original
python -m pip install --no-deps -e Fast3R
```

Do not install CUDA-only packages such as `xformers`, `flash-attn`, or
`deepspeed` on the Mac. They are needed for some official training workflows,
but not for this MPS inference workflow.

Verify that PyTorch can see the Apple GPU:

```bash
python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
```

The expected result is:

```text
MPS available: True
```

## 6. Add the mosque photographs

Put the images anywhere under an `images` directory. Subfolders are allowed:

```text
larabanga_mosque_sfm_dataset 2/
└── images/
    ├── capture_01/
    │   ├── image_001.jpg
    │   └── image_002.jpg
    └── capture_02/
        ├── image_003.jpg
        └── image_004.png
```

Supported extensions are `.jpg`, `.jpeg`, and `.png`. At least two images are
required. For useful geometry, use photographs with strong overlap, limited
motion, and consistent lighting. Mixing unrelated captures or different states
of the building can produce a smeared point cloud.

The dataset directory is ignored by Git because image ownership and repository
size must be handled separately.

## 7. Run a reconstruction

All commands below must be run from the project root with the virtual
environment active.

### VGGT

```bash
python reconstruct.py \
  --model vggt \
  --input-dir "larabanga_mosque_sfm_dataset 2/images" \
  --process-res 504 \
  --confidence-percentile 50 \
  --output reconstruction/larabanga_vggt_mps.ply
```

For a lower-memory run, use a smaller resolution divisible by 14:

```bash
python reconstruct.py \
  --model vggt \
  --input-dir "larabanga_mosque_sfm_dataset 2/images" \
  --process-res 224 \
  --output reconstruction/larabanga_vggt_224.ply
```

### Depth Anything 3

```bash
python reconstruct.py \
  --model da3 \
  --input-dir "larabanga_mosque_sfm_dataset 2/images" \
  --process-res 504 \
  --confidence-percentile 50 \
  --output reconstruction/larabanga_da3_mps.ply
```

Low-memory DA3 run:

```bash
python reconstruct.py \
  --model da3 \
  --input-dir "larabanga_mosque_sfm_dataset 2/images" \
  --process-res 224 \
  --output reconstruction/larabanga_da3_224.ply
```

### Fast3R

Use the 224-pixel mode first on a Mac:

```bash
python reconstruct_fast3r.py \
  --input-dir "larabanga_mosque_sfm_dataset 2/images" \
  --image-size 224 \
  --confidence-percentile 50 \
  --output reconstruction/larabanga_fast3r_224.ply
```

Test Fast3R on only the first eight recursively discovered images:

```bash
python reconstruct_fast3r.py \
  --input-dir "larabanga_mosque_sfm_dataset 2/images" \
  --image-size 224 \
  --max-images 8 \
  --output reconstruction/larabanga_fast3r_test.ply
```

The native-resolution version is:

```bash
python reconstruct_fast3r.py \
  --input-dir "larabanga_mosque_sfm_dataset 2/images" \
  --image-size 512 \
  --output reconstruction/larabanga_fast3r_512.ply
```

This last command may run out of memory when many images are supplied.

## 8. Output files

Each run creates:

- A `.ply` colored point cloud for visualization.
- A matching `.npz` file containing run metadata, image names, confidence
  settings, and model-specific information.

For example:

```text
reconstruction/
├── larabanga_fast3r_224.ply
└── larabanga_fast3r_224.npz
```

Increasing `--confidence-percentile` removes more low-confidence points. Try
values between `50` and `80` when the reconstruction contains excessive noise.

## 9. Visualize the point cloud

Open3D is the recommended Python visualization tool:

```bash
python - <<'PY'
import open3d as o3d

path = "reconstruction/larabanga_fast3r_224.ply"
cloud = o3d.io.read_point_cloud(path)
print(cloud)
o3d.visualization.draw_geometries(
    [cloud],
    window_name="Larabanga Mosque Reconstruction",
    width=1280,
    height=800,
)
PY
```

Inside the Open3D window:

- Drag with the left mouse button to rotate.
- Scroll to zoom.
- Drag with the right mouse button to pan.

CloudCompare and MeshLab can also open the generated `.ply` files.

## 10. Model downloads and cache

On the first run, Hugging Face downloads the selected pretrained weights:

- VGGT: `facebook/VGGT-1B`
- DA3: `depth-anything/DA3-LARGE-1.1`
- Fast3R: `jedyang97/Fast3R_ViT_Large_512`

Downloads can take several minutes and require multiple gigabytes of disk
space. Later runs reuse the local cache.

To place the Hugging Face cache inside this project:

```bash
export HF_HOME="$PWD/.hf-cache"
```

The `.hf-cache` directory is excluded from Git.

## 11. Troubleshooting

### MPS runs out of memory

- Reduce VGGT or DA3 `--process-res` from `504` to `224`.
- Use Fast3R with `--image-size 224`.
- Test fewer Fast3R images with `--max-images 8`.
- Close other GPU-intensive applications.
- Split photographs into consistent capture sessions instead of processing one
  very large mixed collection.

### PyTorch reports that MPS is unavailable

Confirm that Python is running natively on Apple Silicon:

```bash
uname -m
python -c "import platform; print(platform.machine())"
```

Both should normally print `arm64`.

### A model import cannot be found

Confirm the model repositories use the expected names:

```bash
test -d Lite3R/model_VGGT/Original && echo "VGGT source found"
test -d Lite3R/model_DA3-Large/Original && echo "DA3 source found"
test -d Fast3R/fast3r && echo "Fast3R source found"
```

Then reinstall the editable packages from Step 5.

### Fast3R requests FlashAttention or uses a CUDA attention kernel

The official Fast3R repository is CUDA-oriented. The project script changes
each model attention module to `pytorch_auto`, but older upstream code may still
hard-code CUDA autocast inside
`Fast3R/fast3r/croco/models/blocks.py`. Use a Fast3R revision that supports
PyTorch scaled-dot-product attention on the active device, or replace the CUDA
autocast context in its `pytorch_auto` branch with device-aware
`torch.nn.functional.scaled_dot_product_attention`.

### The point cloud is smeared or fragmented

This is usually an input-data issue rather than a file-format problem. Use one
continuous capture sequence with:

- 70–80% overlap between neighboring photographs
- Slow movement around the building
- Minimal people, cars, or vegetation motion
- Stable exposure and lighting
- Sharp, non-duplicated images

## 12. Training and fine-tuning

These scripts perform pretrained-model inference. Fine-tuning Fast3R is a
separate CUDA-oriented workflow requiring calibrated cameras and dense 3D
supervision such as depth maps or point maps. Ordinary RGB photographs alone
are not sufficient supervised training data.

The official Fast3R training instructions are available in the
[Fast3R repository](https://github.com/facebookresearch/fast3r#training).

## Licenses and attribution

This project depends on separately distributed models and source repositories.
Review their licenses before redistributing models or using outputs
commercially. Fast3R is distributed under the FAIR Noncommercial Research
License. The original image dataset is not included in this repository.
