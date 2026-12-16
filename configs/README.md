# Training and evaluation

Run commands from the [project root](../README.md). Training outputs are saved in `runs/`.

To download all pretrained and fine-tuned checkpoints from [Hugging Face](https://huggingface.co/F0LDF1SH/OmniCardio), run

```bash
hf download F0LDF1SH/OmniCardio --include "*.pt" --local-dir checkpoints
```

## Upstream data

Use 125 Hz signals. Scale each PPG and ECG window to [−1, 1]. Store ABP in mmHg for the loader to apply `(ABP - 100) / 50`.

| Dataset | Directory | Waveforms |
| --- | --- | --- |
| Cuffless BP | `data/cuffless4s/` | `Final_sig_combined.npy`, shape `[N, 3, 500]` in PPG, ABP, ECG order |
| PulseDB-MIMIC | `data/pulsedb10s/` | Parts 1–4 have 1,250 samples per row. Part 1 contains `part1_seg_ppg_with_resp.npy`, `part1_seg_bp.npy` and `part1_seg_ecg_with_resp.npy`. |
| HEEDB | `data/heedb/` | `train.npy`, `val.npy` and `test.npy`, each shaped `[N, 12, 1250]`. Shards can go under `train/`, `val/` and `test/`. |

Cuffless BP uses `split.npz` and PulseDB-MIMIC uses `dataset_shards_BP_minmax.npz`. Both store zero-based `train_indices`, `val_indices` and `test_indices`. PulseDB indices span parts 1–4 in order.

For Cuffless BP, `prepare_4s` reserves 20,000 validation and 20,000 test windows (seed 42).

```bash
python3 -m omnicardio.workflow.prepare_4s --config configs/cuffless4s/prepare.yaml
```

## Evaluate pretrained models

### Small and Medium

Greedy decoding covers 33 input and target combinations. For imputation, `eval_lm` scores the gap and `eval_metrics` rescores the full 4 s window.

```bash
c=configs/cuffless4s
python3 -m omnicardio.workflow.eval_codec --config "$c/eval_codec_small.yaml"
python3 -m omnicardio.workflow.eval_lm --config "$c/eval_lm_small.yaml"
python3 -m omnicardio.workflow.eval_metrics --config "$c/rescore_small.yaml"
```

Mean50 averages 50 waveforms sampled at temperature 1. Small and Medium use matching `_small.yaml` and `_medium.yaml` files.

```bash
c=configs/cuffless4s
python3 -m omnicardio.workflow.eval_lm --config "$c/mean50_restoration_ecg_medium.yaml"
python3 -m omnicardio.workflow.eval_lm --config "$c/mean50_bp_medium.yaml"
```

### Medium-F

The four tasks are `ppg_to_ecg`, `ppg_to_abp`, `ecg_imputation` and `ppg_imputation`. PPG → ABP uses epoch 27 and the other three use epoch 30.

```bash
python3 -m omnicardio.workflow.eval_lm --config configs/cuffless4s/eval_medium_ppg_to_ecg.yaml
```

### Large and Extra

We evaluate each model on 20,000 PulseDB-MIMIC windows. Extra predicts the remainder of a 10 s window given 2, 4, 6 or 8 s. We score the forecast at zero lag across 21 input and target combinations.

```bash
python3 -m omnicardio.workflow.eval_lm --config configs/pulsedb10s/eval_lm.yaml
python3 -m omnicardio.workflow.eval_lm --config configs/continuation/eval_lm.yaml
```

For a 6 s forecast, save the first 4 s under `abp` in `prefix.npz`, normalized as `(ABP - 100) / 50`. Extra returns 750 new samples per row.

```bash
python3 -m omnicardio.inference --model extra --task continue --target abp --input prefix.npz --output future.npy
```

## Train CardioCodec and CardioLM

The commands below use one CUDA GPU. For the 4 s experiments we trained CardioLM on eight GPUs with 32 windows per GPU.

```bash
c=configs/cuffless4s
python3 -m omnicardio.workflow.train_codec --config "$c/train_codec_small.yaml"
```

Set `codec_checkpoint` in [train_lm_small.yaml](cuffless4s/train_lm_small.yaml) to `runs/small/codec/checkpoints/codec_last.pt`.

```bash
torchrun --standalone --nproc_per_node=1 -m omnicardio.workflow.train_lm \
  --config configs/cuffless4s/train_lm_small.yaml
```

For [evaluation](cuffless4s/eval_lm_small.yaml), use the same codec and set `lm_checkpoint` to `runs/small/lm/checkpoints/last.pt`.

CardioLM encodes signals during training. To save tokens separately, run `python3 -m omnicardio.workflow.tokenize --config configs/cuffless4s/tokenize_small.yaml`.

### Fine-tune Medium

The four tasks share the same global batch size of 256.

```bash
torchrun --standalone --nproc_per_node=1 -m omnicardio.workflow.finetune \
  --config configs/cuffless4s/finetune_ppg_to_ecg.yaml
```

### Train Large and Extra

Extra uses the Large codec and starts from epoch 100 of Large. Set `init_checkpoint` in [continuation/train_lm.yaml](continuation/train_lm.yaml) to use your own Large model.

```bash
python3 -m omnicardio.workflow.train_codec --config configs/pulsedb10s/train_codec.yaml
torchrun --standalone --nproc_per_node=1 -m omnicardio.workflow.train_lm --config configs/pulsedb10s/train_lm.yaml
torchrun --standalone --nproc_per_node=1 -m omnicardio.workflow.train_lm --config configs/continuation/train_lm.yaml
```

To resume training, set `resume` to the full checkpoint from that run and clear `init_checkpoint`.

## Twelve-lead ECG

OmniCardio-12Lead uses `checkpoints/finetuned/12lead.pt` with `checkpoints/cardiocodec/large.pt` for both waveform reconstruction and downstream classification.

Save normalized Lead II recordings as `lead_ii.npy` (`float32`, `[N, 1250]`). The output has shape `[N, 12, 1250]` and retains the measured lead.

```bash
python3 -m omnicardio.workflow.lead_ii_q0 generate --input lead_ii.npy --output runs/pred.npy
```

| Task | Dataset | Decoding |
| --- | --- | --- |
| Waveform reconstruction | PTB-XL | Greedy |
| Per-lead correlations | HEEDB | Mean50 |
| Diagnostic classification | PTB-XL | Greedy |

To score the reconstructed waveforms after [preparing PTB-XL](#ptb-xl), use the fold 10 recordings from the 12-lead cache.

```bash
python3 -m omnicardio.workflow.lead_ii_q0 evaluate --ptbxl-cache runs/ptbxl/12lead/clean.npz \
  --output runs/ptbxl_reconstruction.json
```

Order the HEEDB leads as I, II, III, aVR, aVL, aVF and V1–V6. Use normalized `float32` or `int16` scaled by 32,767. Supply one patient ID per test window in row order. Include the site in each ID.

```bash
python3 -m omnicardio.workflow.lead_ii_q0 evaluate --data data/heedb \
  --draws 50 --draw-batch 50 --batch-size 4 --seed 42 --patient-ids data/heedb/patient_ids.npy \
  --output runs/fig3g.json
```

For HEEDB, we average zero-lag Pearson correlations within each patient, then across 75,380 patients (308,198 windows). Undefined correlations count as zero. The JSON fields are `patient_macro.generated.by_lead` and `patient_macro.generated.macro.pcc`.

To [fine-tune Large](lead_ii/q0.yaml) on HEEDB, tokenize the recordings and train the generator. Tokenization also fits the linear baseline. Add `--affine runs/lead_tokens/affine.json` to either evaluation command to include it.

```bash
python3 -m omnicardio.workflow.lead_ii_q0 tokenize --data data/heedb --tokens runs/lead_tokens
python3 -m omnicardio.workflow.lead_ii_q0 train --tokens runs/lead_tokens --output runs/lead
```

To use your trained generator, pass `--checkpoint runs/lead/12lead.pt` to `generate` or `evaluate`.

## Downstream tasks

### WESAD and MIMIC PERform AF

| Dataset | Input files | Output |
| --- | --- | --- |
| WESAD | `data/raw/WESAD/S*/S*.pkl` | `results/wesad/` |
| MIMIC PERform AF | `mimic_perform_af_data.mat` and `mimic_perform_non_af_data.mat` in `data/raw/mimic_perform_af/` | `results/mimic_perform_af/` |

```bash
python3 -m down_stream_tasks.wesad.prepare
python3 -m down_stream_tasks.mimic_perform_af.prepare
python3 -m down_stream_tasks.mimic_perform_af.fit
for model in small medium large extra
do
  python3 -m down_stream_tasks.wesad.evaluate --model "$model"
  python3 -m down_stream_tasks.mimic_perform_af.evaluate --model "$model" --heads results/mimic_perform_af/heads
done
```

WESAD reports HR (bpm), RMSSD (ms), SDNN (ms) and pNN50 (percentage points) errors. AF scores are averages over [ten patient folds](downstream/af_folds.json) with 26 test participants. Seven others appear only in training.

For both datasets, we preprocess each 10 s window before passing the first 4 s to Extra.

### PTB-XL

Place `ptbxl_database.csv`, `scp_statements.csv` and the 500 Hz WFDB files from PTB-XL 1.0.3 in `data/ptbxl/`. We train classifiers on recorded ECGs from folds 1–8, select models on fold 9 and test all conditions on fold 10.

```bash
for p in 4s 10s 12lead
do
  python3 -m down_stream_tasks.ptbxl prepare --protocol "$p" --data data/ptbxl
  python3 -m down_stream_tasks.ptbxl train --protocol "$p"
  python3 -m down_stream_tasks.ptbxl generate --protocol "$p"
  python3 -m down_stream_tasks.ptbxl evaluate --protocol "$p"
done
```

The 4 s and 10 s protocols use Mean50. For the linear baseline, add `--affine runs/lead_tokens/affine.json` to `generate --protocol 12lead`. Results are in `runs/ptbxl/<protocol>/metrics.csv` and `metrics_by_seed.csv`.

### PulseDB-VitalDB

Extract the VitalDB subject files from PulseDB v2.0 into `data/raw/PulseDB/VitalDB/`. Extra uses 4 s of ABP to forecast the next 6 s.

```bash
python3 -m down_stream_tasks.vitaldb_bp.prepare
python3 -m down_stream_tasks.vitaldb_bp.evaluate
```

`results/vitaldb_bp/forecast.csv` reports patient-weighted errors in SBP, DBP and MAP, macro-F1 for SBP direction and average precision for MAP below 65 mmHg. We estimate pressures for each draw before averaging.

To recompute the [population means](downstream/vitaldb_bp.yaml), run `python3 -m down_stream_tasks.vitaldb_bp.population` on PulseDB-MIMIC and evaluate with `--population data/vitaldb_bp/population.json`. This uses `part_offsets` in the split file, the cumulative part sizes starting at zero.

## Tests

```bash
python3 -m pytest -q
python3 tests/test_upstream_smoke.py
python3 tests/test_downstream_smoke.py --device cuda
```

The upstream test uses one CUDA GPU. The downstream test runs Small and Extra on synthetic recordings. Use `--fake` to test preprocessing and scoring alone. Set `OMNICARDIO_PTBXL_CHECKPOINTS=checkpoints` for PTB-XL tests with pretrained generators.
