# Gaussian splats for held-out view synthesis

This project evaluates how well 3D Gaussian Splatting reconstructs held-out
viewpoints in four LERF-OVS scenes. **Interpolation** holds out every eighth
registered frame plus all annotated frames. **Extrapolation** holds out a
reviewed block of consecutive frames.

Each run trains on the remaining images and initializes its splats with COLMAP
points triangulated from training images. Camera poses and intrinsics come from
the supplied calibration and may reflect the original full-scene reconstruction.

## Results

Mean PSNR and AlexNet LPIPS are computed over all held-out views in each run.

| Scene | Interp. views | Interp. PSNR (dB) ↑ | Interp. LPIPS ↓ | Extrap. views | Extrap. PSNR (dB) ↑ | Extrap. LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Figurines | 40 | 23.63 | 0.187 | 37 | 18.63 | 0.314 |
| Ramen | 22 | 24.20 | 0.153 | 16 | 21.34 | 0.203 |
| Teatime | 27 | 23.79 | 0.249 | 22 | 20.02 | 0.347 |
| Waldo Kitchen | 28 | 20.98 | 0.240 | 23 | 20.26 | 0.299 |

Extrapolation scored lower on PSNR and higher on LPIPS in all four scenes.
Figurines had the largest PSNR drop (5.00 dB). The two splits evaluate different
sets of views.

![Figurines extrapolation. The render preserves the tabletop toys but washes out the view through the window.](assets/readme/figurines-extrapolation-frame_00169.jpg)

**Figurines extrapolation, frame 00169** · Reference on the left, render on the
right. The toys remain recognizable, but the buildings and hillside become
bright patches. This view scored **11.73 dB PSNR** and **0.465 LPIPS**.

### Held-out view comparisons

Each pair shows the reference photograph on the left and the render on the
right for the lowest-LPIPS view in that run.

| Scene | Interpolation | Extrapolation |
| --- | --- | --- |
| Figurines | ![Figurines interpolation, frame_00009. Reference on the left, render on the right.](assets/readme/figurines-interpolation-frame_00009.jpg)<br>`frame_00009` · LPIPS 0.042 | ![Figurines extrapolation, frame_00140. Reference on the left, render on the right.](assets/readme/figurines-extrapolation-frame_00140.jpg)<br>`frame_00140` · LPIPS 0.173 |
| Ramen | ![Ramen interpolation, frame_00006. Reference on the left, render on the right.](assets/readme/ramen-interpolation-frame_00006.jpg)<br>`frame_00006` · LPIPS 0.085 | ![Ramen extrapolation, frame_00075. Reference on the left, render on the right.](assets/readme/ramen-extrapolation-frame_00075.jpg)<br>`frame_00075` · LPIPS 0.123 |
| Teatime | ![Teatime interpolation, frame_00057. Reference on the left, render on the right.](assets/readme/teatime-interpolation-frame_00057.jpg)<br>`frame_00057` · LPIPS 0.147 | ![Teatime extrapolation, frame_00139. Reference on the left, render on the right.](assets/readme/teatime-extrapolation-frame_00139.jpg)<br>`frame_00139` · LPIPS 0.191 |
| Waldo Kitchen | ![Waldo Kitchen interpolation, frame_00105. Reference on the left, render on the right.](assets/readme/waldo_kitchen-interpolation-frame_00105.jpg)<br>`frame_00105` · LPIPS 0.084 | ![Waldo Kitchen extrapolation, frame_00046. Reference on the left, render on the right.](assets/readme/waldo_kitchen-extrapolation-frame_00046.jpg)<br>`frame_00046` · LPIPS 0.123 |

Reference photographs come from the expanded LERF-OVS dataset. [LERF project](https://www.lerf.io/) · [LangSplat dataset release](https://github.com/minghanqin/LangSplat#datasets)

The [per-view scores](results/lerf_ovs/per-view.csv) reproduce the table above.
[Run provenance](results/lerf_ovs/provenance.json) records source revisions,
input checksums, and available environment details from the saved Kaggle runs.

<details>
<summary>Recompute the table with Python</summary>

Run from the repository root.

```python
import csv
from collections import defaultdict
from statistics import mean

runs = defaultdict(list)
with open("results/lerf_ovs/per-view.csv", newline="") as f:
    for row in csv.DictReader(f):
        runs[row["scene"], row["split"]].append(row)

for (scene, split), views in sorted(runs.items()):
    psnr = mean(float(view["psnr_db"]) for view in views)
    lpips = mean(float(view["lpips"]) for view in views)
    print(scene, split, len(views), f"{psnr:.2f} dB", f"{lpips:.3f}")
```

</details>

## Reproduce Figurines

1. Use Python 3.10 or later and install CUDA-enabled PyTorch. Then run
   `python -m pip install -r requirements.txt`.
2. Download and extract LERF-OVS. In the YAML you plan to run, set
   `dataset_root` to the extracted `lerf_ovs/` folder containing the scene
   directories and `label/`, and set `workspace` to a writable output folder.
   [Download LERF-OVS with COLMAP data](https://drive.google.com/file/d/1QF1Po5p5DwTjFHu6tnTeYs_G0egMVmHt/view?usp=sharing)
3. For PSNR and LPIPS alone, set `acceptance.compare_renderers: false` in the
   YAML. For the additional renderer comparison, install the original INRIA
   `diff-gaussian-rasterization` extension at revision
   `59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d`.
4. Run either config from the repository root.

```bash
python run_pipeline.py --config configs/runs/lerf_ovs/interpolation/figurines.yaml
python run_pipeline.py --config configs/runs/lerf_ovs/extrapolation/figurines.yaml
```

Both configs use their [committed split manifests](splits/lerf_ovs/figurines).
The runner verifies the split, rebuilds or verifies the training-only COLMAP
cloud, trains the splats, renders the held-out views, and writes the results.
Look for `acceptance/acceptance.json` and `package/renders/` under
`<workspace>/lerf_ovs/figurines/<split>/`.

Use `python run_pipeline.py --help` to see individual stages. To design a new
extrapolation split, copy the scene config, set a fresh `manifest` path and
`workspace`, and run `--stage propose-split`. Record the approved block and
reviewer in the copied YAML, then run `--stage make-split` to create its
manifest.
