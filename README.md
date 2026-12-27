# RustNet: Wheat Stripe Rust Segmentation

Code for the article *"RustNet: Attention-Guided, Pretrained Full-Resolution Segmentation of Wheat Stripe Rust in Field Images"*.

## Main notebook

`RustNet_Wheat_Rust_v5_benchmarks.ipynb` contains the training and evaluation used in the article: the five-variant model comparison, the three-model ensemble, test-time augmentation and the extended metrics. It also has a DeepLabV3 and SegFormer benchmark cell, whose results are not reported in the article.

## Scripts

| Script | Purpose |
|---|---|
| `run.py` | Runs the v5 notebook from the command line, outside Google Colab |
| `count_macs.py` | Operation (GMAC) and parameter counts |
| `bootstrap.py` | 95% bootstrap confidence intervals from the saved prediction masks |
| `requirements.txt` | Python packages |

## Data

NUST Wheat Rust Disease (NWRD) dataset, CC BY 4.0: https://doi.org/10.5281/zenodo.21672928
See also https://github.com/wakeeldaoula/RustNetDataset

The data folder must contain `train/images`, `train/masks`, `test/images` and `test/masks`.

## How to run

    pip install -r requirements.txt
    python run.py --data-dir /path/to/NWRD --out runs
    python count_macs.py
    python bootstrap.py --pred runs/runs_v3/APF_down050_p256/results/pred_masks --masks /path/to/NWRD/test/masks

A GPU is needed for full training (the article used an NVIDIA T4). Add `--benchmarks` to also train DeepLabV3 and SegFormer.

In Google Colab, open the v5 notebook and set `ZIP_PATH` and `SAVE_DIR` to your own Drive folders.

## Notes

Some comments in the notebooks are in Roman Urdu. Results can vary slightly with hardware and library versions.
