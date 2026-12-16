<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/omnicardio-dark.svg">
    <img src="assets/omnicardio-light.svg" alt="OmniCardio" width="405">
  </picture>
  <h3>A Scalable Autoregressive Foundation Model for Versatile Cardiovascular Signal Generation</h3>
  <p><b>Zheyu Wang</b><sup>1,2,*</sup> · <b>Yuyang Miao</b><sup>1,2,*,†</sup> · <b>Haoran Chen</b><sup>1</sup> · <b>Luyun Fan</b><sup>3</sup> · <b>Danilo P. Mandic</b><sup>4</sup> · <b>Liyuan Wang</b><sup>1,2,†</sup></p>
  <p>
    <sup>1</sup> Department of Psychological and Cognitive Sciences, Tsinghua University<br>
    <sup>2</sup> IDG/McGovern Institute for Brain Research, Tsinghua University<br>
    <sup>3</sup> Beijing Anzhen Hospital, Capital Medical University<br>
    <sup>4</sup> Department of Electrical and Electronic Engineering, Imperial College London
  </p>
  <p><sup>*</sup> Equal contribution &nbsp; · &nbsp; <sup>†</sup> Corresponding authors</p>
  <p><a href="https://arxiv.org/abs/2612.24164"><img alt="Paper" src="https://img.shields.io/badge/arXiv-2612.24164-b31b1b?style=for-the-badge"></a>&nbsp;<a href="https://huggingface.co/F0LDF1SH/OmniCardio"><img alt="Model weights" src="https://img.shields.io/badge/Hugging_Face-Weights-ffcb47?style=for-the-badge"></a>&nbsp;<a href="https://huggingface.co/F0LDF1SH/OmniCardio/resolve/main/media/OmniCardio_60s_1080p.mp4"><img alt="Watch the 60-second film" src="https://img.shields.io/badge/Watch-Film_60s-078572?style=for-the-badge"></a></p>
  <p><a href="#results">Results</a> · <a href="#model-zoo">Model zoo</a> · <a href="#quickstart">Quickstart</a> · <a href="#training-and-evaluation">Training and evaluation</a> · <a href="#citation">Citation</a> · <a href="assets/credits.md">Credits</a></p>
</div>

<a href="https://huggingface.co/F0LDF1SH/OmniCardio/resolve/main/media/OmniCardio_60s_1080p.mp4"><img src="assets/signals.webp" width="100%" alt="Watch the film. Simultaneous ECG, arterial pressure and pulse signals from PulseDB alongside an animated heart."></a>

<h3 align="center">One model · Three signals · 33 generation settings</h3>

## Highlights

OmniCardio generates electrocardiograms (ECG), arterial blood pressure (ABP) and photoplethysmograms (PPG) at 125 Hz. It can remove noise, fill gaps and translate between signals. Fine-tuned variants extend recordings or generate eleven ECG leads from Lead II. We trained OmniCardio-Large on **8,424 hours** of PulseDB-MIMIC recordings.

![CardioCodec maps PPG, ABP and ECG into a shared vocabulary. CardioLM generates tokens for denoising, imputation, translation or continuation.](assets/fig-framework.jpg)

<sub>Figure 1b · The same sequence format covers noisy, incomplete and missing signals. Continuation uses the fine-tuned Extra model.</sub>

[CardioCodec](omnicardio/cardiocodec) compresses a 10-second waveform from **1,250 samples to 125 tokens**. All three signals share a vocabulary of 64 codes. [CardioLM](omnicardio/cardiolm) predicts the target tokens one at a time, and CardioCodec turns them back into a waveform.

<details>
<summary>Inside CardioCodec and CardioLM</summary>

![The signal encoders, residual quantizer, decoders, attention mask and rotary positions.](assets/fig-architecture.jpg)

<sub>Figure 2a–b · Each signal has its own encoder and decoder. The transformer attends to all observed tokens and only the preceding target tokens when predicting the next one.</sub>

</details>

## Results

| Task | Dataset | Metric | Input or baseline | OmniCardio |
|:--|:--|:--|:--|--:|
| Heart rate from wrist PPG | WESAD | MAE ↓ | Direct PPG · 19.30 bpm | **4.12 bpm** |
| Atrial fibrillation detection | MIMIC PERform AF | Accuracy ↑ | ECG with a 3 s gap · 62.8% | **95.0%** |
| ECG classification after denoising | PTB-XL | Macro AUROC ↑ | Noisy Lead II · 0.676 | **0.805** |
| Twelve-lead classification | PTB-XL | Macro AUROC ↑ | Lead II + 11 zero channels · 0.603 | **0.812** |
| Mean arterial pressure forecast | PulseDB-VitalDB | MAE ↓ | 4 s observed, next 6 s scored | **1.27 mmHg** |

On WESAD, estimating heart rate from a generated ECG reduced error by **79%** relative to wrist PPG. For twelve-lead classification, the same frozen classifiers scored **0.892** on recorded twelve-lead ECGs. See [Figures 4 and 5](https://arxiv.org/html/2612.24164v1#S2.F4) for the evaluation protocols.

### Atrial fibrillation detection

![Accuracy, AUROC, sensitivity and specificity for AF detection on 10-second MIMIC PERform AF segments.](assets/fig-af.jpg)

<sub>Figure 4g–j · MIMIC PERform AF, 26 patients. Gold bars show OmniCardio-Large. ECG-I denotes an incomplete ECG and ECG-G a generated ECG. The imputation comparison uses the same classifier before and after filling a three-second gap.</sub>

### Blood pressure forecasting

![OmniCardio-Extra compared with population mean and linear baselines on PulseDB-VitalDB.](assets/fig-pressure.jpg)

<sub>Figure 5d · Four seconds of arterial pressure were used to forecast the next six seconds. Mean arterial pressure error was 1.27 mmHg across 2,681 patients. The final two plots show detection of mean arterial pressure below 65 mmHg.</sub>

## Model zoo

[Download the checkpoints](https://huggingface.co/F0LDF1SH/OmniCardio) · [Choose a codec and generator](https://huggingface.co/F0LDF1SH/OmniCardio#checkpoints)

| OmniCardio model | Input | Tasks |
| --- | --- | --- |
| Small, Medium | 4 s | Pretrained models for denoising, imputation and cross-signal translation |
| Medium-F | 4 s | Four fine-tuned Medium models for ECG imputation, PPG imputation, PPG-to-ECG and PPG-to-ABP translation |
| Large | 10 s | Pretrained model for denoising, imputation and cross-signal translation |
| Extra | 2, 4, 6 or 8 s | Fine-tuned Large model for signal continuation to a total duration of 10 s |
| 12Lead | 10 s of Lead II | Fine-tuned Large model for jointly generating the other eleven ECG leads while retaining Lead II |

### From Lead II to twelve leads

![PTB-XL recording with Lead II given and eleven generated leads overlaid on recorded ECGs.](assets/fig-leads.jpg)

<sub>Figure 3g · A single PTB-XL example. Green shows the model output and black shows the recorded reference. Each column displays a different 2.5-second interval.</sub>

## Quickstart

We use Python 3.9 and PyTorch with CUDA for training.

```bash
git clone https://github.com/THU-NeuroML/OmniCardio.git
cd OmniCardio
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

<img src="assets/examples.jpg" width="100%" alt="Recorded PPG to generated ECG, a 1.2-second ECG gap filled, and a six-second ABP forecast from four seconds of observation.">

<sub>Selected waveform examples from Figures 2d, 3c and 5a. The first two use Cuffless BP and the third uses PulseDB. Colored segments in the last two panels show generated samples.</sub>

## Training and evaluation

We pretrain Small and Medium on [Cuffless BP](https://doi.org/10.24432/C5B602) and Large on [PulseDB-MIMIC](https://github.com/pulselabteam/PulseDB). We then fine-tune Large on PulseDB-MIMIC for continuation and on [HEEDB](https://bdsp.io/content/heedb/) for [twelve-lead ECG generation](configs/README.md#twelve-lead-ecg).

| Downstream dataset | Task |
| --- | --- |
| [WESAD](https://doi.org/10.24432/C57K5T) | Heart rate and heart rate variability estimation |
| [MIMIC PERform AF](https://ppg-beats.readthedocs.io/en/latest/datasets/mimic_perform_af/) | Atrial fibrillation detection |
| [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) | ECG classification |
| [PulseDB-VitalDB](https://github.com/pulselabteam/PulseDB) | Blood pressure forecasting |

See the [experiment guide](configs/README.md) for data formats, training commands and [downstream evaluation](configs/README.md#downstream-tasks).

## Citation

```bibtex
@misc{wang2026omnicardio,
  title = {A Scalable Autoregressive Foundation Model for Versatile Cardiovascular Signal Generation},
  author = {Wang, Zheyu and Miao, Yuyang and Chen, Haoran and Fan, Luyun and Mandic, Danilo P. and Wang, Liyuan},
  year = {2026},
  eprint = {2612.24164},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2612.24164}
}
```

## Contact

If you encounter issues or wish to discuss collaborations, feel free to contact [Yuyang Miao](mailto:ym520@ic.ac.uk) or [Zheyu Wang](mailto:welda.z.wang@gmail.com)!
