#!/usr/bin/env bash
# The complete analysis, in order. Usage: WORK=/path/to/work bash code/run_all.sh /path/to/corpora
# Scripts that end in _gpu.py need a GPU. They skip finished parts, so the script can be started again after an interruption.
# On a cluster, submit the GPU steps as separate jobs; --shard I --nshards N divides a step into N jobs.
set -euo pipefail
export WORK=${WORK:?set WORK to a folder with about 20 GB of free space}
cd "$(dirname "$0")"

# 1. recordings, descriptors, hidden states and classifiers
python 1_models/prepare_recordings.py --audio "$1"
python 1_models/extract_egemaps.py
python 1_models/download_encoders.py
for e in XLS-R WavLM HuBERT; do python 1_models/hidden_states_gpu.py --encoder $e; done
python 1_models/train_catboost.py
python 1_models/train_linear_classifiers.py

# 2. RQ1 and RQ2: acoustics, IG in time, match of the dominant concepts
python 2_concept_match/acoustic_tables.py
python 2_concept_match/acoustic_cues.py
python 2_concept_match/adaptive_ig_gpu.py
python 2_concept_match/concept_match.py
python 2_concept_match/positive_controls.py

# 3. RQ3: the same functions of the 88 descriptors
for s in CatBoost XLS-R WavLM HuBERT; do python 3_descriptor_comparison/explain_maps_gpu.py --scores $s; done
python 3_descriptor_comparison/summarize.py
python 3_descriptor_comparison/compare_encoders.py

# 4. RQ4: the waveform
for e in XLS-R WavLM HuBERT; do python 4_waveform_comparison/explain_waveform_gpu.py --encoder $e; done
python 4_waveform_comparison/summarize.py
