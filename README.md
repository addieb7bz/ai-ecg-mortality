# AI-ECG mortality score (E-score)

Code and weights to compute the E-score from one 12-lead ECG and to reproduce the public-cohort results of the paper (CODE-15% and SaMi-Trop).

The model is [ECG-FM](https://github.com/bowang-lab/ECG-FM) fine-tuned on 341,151 public CODE-15% ECGs: 10 models, averaged. The E-score is the percentile (0–100) of the predicted 1-year risk among the CODE-15% ECGs.

**Non-commercial use only!** Code and weights are licensed under [CC BY-NC 4.0](LICENSE). Research use only. Not a medical device.

## Install

```bash
pip install -r requirements.txt
pip install git+https://github.com/Jwoo5/fairseq-signals
gh release download v1.0 --dir weights
```

The ECG-FM base weights are downloaded automatically from `wanglab/ecg-fm`.

## Score an ECG

```bash
python predict.py --weights weights --input ecgs.npy --format 10s --out scores.csv
```

`ecgs.npy`: (N, 12, 4096), millivolts, 400 Hz, leads I, II, III, aVR, aVL, aVF, V1–V6. `--format 10s` converts full 10 s ECGs to the clinical report format used in the paper (2.5 s per lead, continuous lead II). Leave it out if the ECGs are already in that format.

## Reproduce the paper

Download [CODE-15%](https://doi.org/10.5281/zenodo.4916206) and [SaMi-Trop](https://doi.org/10.5281/zenodo.4905618), then:

```bash
export CODE15_DIR=/path/to/code15 SAMI_DIR=/path/to/samitrop RUN_DIR=runs
python training/prepare_data.py
```

| Result | Command | Expected |
|---|---|---|
| E-score vs age, age/sex displacement, latent-space alignment | `python analysis/public_cohorts.py --weights weights` | [public_cohorts.json](results/public_cohorts.json) |
| Repeated ECGs in CODE-15% | `python analysis/serial_ecg.py --model weights/single_ecg_model.pt` | [serial_ecg.json](results/serial_ecg.json) |
| Waveform factors (factor 9) | `python vae/extract_beats.py`<br>`python vae/test_markers.py --vae weights/vae --sami-scores runs/sami_score_1y.npy` | [vae_markers_code15_samitrop.csv](results/vae_markers_code15_samitrop.csv) |

Run them in this order; a GPU is needed. For the waveform factors, first unzip `vae_z24tc10.zip` from the release so that `weights/vae/` holds `vae.pt`, `lead_scale.npy` and `selection_discovery.npz`.

<details>
<summary>Retrain the models</summary>

| Model | Script |
|---|---|
| Combined (trained on the report format) | `training/s3_diag.py --arm survage --fold k` |
| Teacher (10 s ECGs) | `training/s6_distill.py --stage teacher2 --fold k` |
| Student (distilled from the teacher) | `training/s6_distill.py --stage student --fold k` |
| Single-ECG model (repeated-ECG analysis) | `training/single_ecg.py` |
| Waveform VAE | `vae/train.py` |
| Comparison of the training steps (Supplementary Table 1) | `training/eval_code15_oof.py` |

k = 1–5. Folds are in `data/code15_split_labels.csv.gz`. Training of the 10 models starts from 10 s fold models of an earlier pipeline, which are not part of this release.

</details>

## Licence

**Non-commercial use only!** Code and model weights: [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/), see `LICENSE`. For commercial use, contact the authors. Please cite this work (`CITATION.cff`), CODE-15% (CC BY 4.0) and ECG-FM (MIT).
