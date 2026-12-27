# TreeSHAP and Integrated Gradients in Arabic speech emotion recognition

Code and result tables for the paper

> Dwi Haryani and Hamdi A. Al-Jamimi. *Why Do Speech Emotion Explanations Disagree? Separating Explainer, Reference, and Model Effects in TreeSHAP and Integrated Gradients.*

King Fahd University of Petroleum & Minerals (KFUPM) and SDAIA-KFUPM Joint Research Center for Artificial Intelligence.

Two classifiers are trained on four Arabic corpora (SAUDI, YSED, ERD-MA, KEDAS) and explained on the same recordings: CatBoost on 88 eGeMAPS descriptors with TreeSHAP, and XLS-R 300M with a linear layer on the waveform with Integrated Gradients (IG).

| Question | Result |
|---|---|
| RQ1. How do acoustics, TreeSHAP relevance and IG over time vary by corpus and emotion? | Descriptor rankings differ between corpora; the 20 highest of 100 time bins hold 46.0 to 54.5% of the IG mass |
| RQ2. Do TreeSHAP and IG name the same acoustic concept more often than chance? | 19.8% of 996 recordings match, against 19.9% after re-pairing (p = 0.9586) |
| RQ3. Where does the disagreement come from? | On the 88 descriptors, replacing IG by Shapley values costs 0.002 of rank correlation; changing the reference, the model or the model form costs 0.102 to 0.115 each |
| RQ4. Do IG and Shapley values agree on the waveform? | Weakly (0.136 to 0.300) for XLS-R, WavLM and HuBERT with three references |

## Check the numbers and redraw the figures

No audio, model or GPU is needed.

```bash
pip install numpy pandas matplotlib
python check_numbers.py               # recomputes the main numbers and compares them with the paper
python figures/make_figures.py        # draws Figures 2 to 10 into figures/out/
```

## Contents

```
data/       recordings (anonymous IDs, partitions, folds), descriptor lists, model settings
code/       the analysis in four steps, and the modules they share
results/    tables behind the paper
figures/    figure script and the figures of the paper
docs/       interactive introduction to TreeSHAP, IG and the concept comparison
```

| Step | Folder | Content | Results |
|---|---|---|---|
| 1 | `code/1_models` | audio preparation, eGeMAPS, hidden states, CatBoost with TreeSHAP, linear classifiers | `performance/` |
| 2 | `code/2_concept_match` | RQ1 and RQ2: acoustics, adaptive IG, match of dominant concepts, positive controls | `acoustics/`, `concept_match/`, `positive_controls/`, `example_recording/` |
| 3 | `code/3_descriptor_comparison` | RQ3: IG and Shapley values on the same functions of the descriptors | `descriptor_agreement/` |
| 4 | `code/4_waveform_comparison` | RQ4: IG and Shapley values on the waveform, three encoders and three references | `waveform/` (per recording), `waveform_agreement/` |

## Run the complete analysis

This needs the four corpora, a GPU and about 20 GB of disk space.

```bash
pip install -r requirements.txt
WORK=/path/to/work bash code/run_all.sh /path/to/corpora
```

`/path/to/corpora` holds one folder per corpus (`SAUDI`, `YSED`, `ERDMA`, `KEDAS`) with the WAV files under their published names. ERD-MA is written `ERDMA` in the code and tables. The script lists every command and can be started again after an interruption.

## Data and evaluation

The repository contains no audio, no file names and no speaker attributes. The corpora are available from their providers:

| Corpus | Source |
|---|---|
| SAUDI | Aljuhani et al. (2021), doi:10.1109/ACCESS.2021.3110992 |
| YSED | Derhem et al. (2025), doi:10.1016/j.dib.2025.112233 |
| ERD-MA | Ouali and El Garouani (2025), doi:10.1016/j.dib.2025.112005 |
| KEDAS | Belhadj et al. (2022), doi:10.1109/ISNIB57382.2022.10075694; distributed by the Linguistic Data Consortium |

**`data/recordings.csv`** lists the 6,660 recordings.

| Column | Meaning |
|---|---|
| `recording` | first 16 characters of the SHA-256 of the prepared 16 kHz audio file. `prepare_recordings.py` finds the ID for anyone who has the corpus. `-2` marks the second copy of 33 identical ERD-MA files |
| `partition` | development or test partition of RQ1, RQ2 and RQ4 |
| `fold` | fold of RQ3; -1 for second copies, which are left out |
| `speaker` | anonymous code in random order. For SAUDI, which has no speaker information, it stands for the source clip. Two groups of ERD-MA files have no speaker label |

**Separation of training and test data.**

- No audio file occurs in both partitions. The 33 pairs of identical files all lie in the development partition.
- The partitions of RQ1, RQ2 and RQ4 were drawn by utterance. Every test recording with a speaker label comes from a speaker who also occurs in the development partition (`results/concept_match/speaker_overlap.csv`). The accuracies on this partition therefore do not describe unseen speakers.
- The folds of RQ3 keep all recordings of a speaker, or of a SAUDI source clip, together. Scores, maps and scaling are fitted without the test fold. `results/performance/macro_f1.csv` gives the accuracy in both settings. Its XLS-R scores come from a refitted classifier that reproduces 999 of the 1,000 test predictions in `test_predictions.csv`; for YSED this gives 0.840 instead of the 0.835 in the paper.
- Tree numbers and other CatBoost settings were selected by cross-validation inside the development partition. They are also used for the folds of RQ3, whose test folds contain development recordings.

## Notes on reproduction

- Tables by corpus and emotion in `concept_match/` use 5,000 re-pairings, the overall tests in `summary.json` 20,000.
- Speakers are resampled in the order of their labels. Because the published codes are in random order, intervals recomputed from `results/waveform/` can differ from the paper by up to 0.01. Means are not affected.
- `descriptor_agreement/numerical_checks.csv` summarises the checks of all maps and folds by median and maximum.

Please cite the paper (`CITATION.cff`) if you use the code or the tables.
