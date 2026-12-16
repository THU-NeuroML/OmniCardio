<h1 align="center">OmniCardio</h1>

<p align="center">
  <strong>A scalable autoregressive foundation model for versatile cardiovascular signal generation</strong>
</p>

<p align="center">
  Zheyu Wang<sup>*</sup>, Yuyang Miao<sup>*</sup>, Haoran Chen, Luyun Fan, Danilo P. Mandic, and Liyuan Wang<br>
  <sup>*</sup>Equal contribution
</p>

OmniCardio is an autoregressive model for generating cardiovascular waveforms from one or more recorded signals. [CardioCodec](omnicardio/cardiocodec) encodes photoplethysmography (PPG), electrocardiogram (ECG) and arterial blood pressure (ABP) signals as discrete tokens. [CardioLM](omnicardio/cardiolm) predicts the tokens for the target waveform, which CardioCodec then decodes.

| OmniCardio model | Input | Tasks |
| --- | --- | --- |
| Small, Medium | 4 s | Pretrained models for denoising, imputation and cross-signal translation |
| Medium-F | 4 s | Four fine-tuned Medium models for ECG imputation, PPG imputation, PPG-to-ECG and PPG-to-ABP translation |
| Large | 10 s | Pretrained model for denoising, imputation and cross-signal translation |
| Extra | 2–8 s | Fine-tuned Large model for signal continuation to a total duration of 10 s |
| 12Lead | 10 s of Lead II | Fine-tuned Large model for jointly generating the other eleven ECG leads while retaining Lead II |

## 📌 Quick start

We use Python 3.9 and PyTorch with CUDA for training. Run the following commands from the repository root.

```bash
python3 -m pip install -r requirements.txt "huggingface_hub>=0.36"
```

### Generate ECG from PPG

Download the CardioCodec and CardioLM checkpoints for OmniCardio-Small from [Hugging Face](https://huggingface.co/F0LDF1SH/OmniCardio).

```bash
hf download F0LDF1SH/OmniCardio cardiocodec/small.pt cardiolm/small.pt \
  --local-dir checkpoints
```

Prepare `ppg.npy` with one 4-second window per row. Sample at 125 Hz and scale each window to [−1, 1].

```python
import numpy as np

ppg = np.load("ppg.npy")  # [batch_size, 500]
np.savez("input.npz", ppg=ppg)
```

```bash
python3 -m omnicardio.inference --model small --input input.npz \
  --task translate --target ecg --output ecg.npy
```

`ecg.npy` contains one normalized ECG per input window. Decoding is greedy by default. Use `--draws 50` to average 50 sampled waveforms or `--draws 50 --return-draws` to save them individually.

## 🔁 Training and evaluation

We pretrain Small and Medium on [Cuffless BP](https://doi.org/10.24432/C5B602) and Large on [PulseDB-MIMIC](https://github.com/pulselabteam/PulseDB). We then fine-tune Large on PulseDB-MIMIC for continuation and on [HEEDB](https://bdsp.io/content/heedb/) for [twelve-lead ECG generation](configs/README.md#twelve-lead-ecg).

| Downstream dataset | Task |
| --- | --- |
| [WESAD](https://doi.org/10.24432/C57K5T) | Heart rate and heart rate variability estimation |
| [MIMIC PERform AF](https://ppg-beats.readthedocs.io/en/latest/datasets/mimic_perform_af/) | Atrial fibrillation detection |
| [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) | ECG classification |
| [PulseDB-VitalDB](https://github.com/pulselabteam/PulseDB) | Blood pressure forecasting |

See the [experiment guide](configs/README.md) for data formats, training commands and [downstream evaluation](configs/README.md#downstream-tasks).

## 📬 Contact

If you encounter issues or wish to discuss collaborations, please contact Yuyang Miao(ym520@ic.ac.uk) or Zheyu Wang(welda.z.wang@gmail.com).