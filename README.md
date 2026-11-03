# speech-topic-localization
Code repository for the paper 
[Reusing Latent Speech Representations for Query-Conditioned Topic Localization in Transcripts](https://aclanthology.org/2026.emnlp-main.2701/)
(EMNLP 2026 Main Conference).

## Setup

Use Python 3.12 and run from the repository root:

```bash
python -m pip install -r requirements.txt
```

These dependencies cover training, evaluation, and inference from preprocessed
transcripts. See [preprocessing](preprocessing/README.md) for Whisper transcription,
encoder-state extraction, and downloading Euronews topic titles.

## Checkpoints

The four checkpoints were trained jointly on Euronews (six languages) and YTSeg.
All models receive a text query.

| Model ID | Recording features | Checkpoint directory |
| --- | --- | --- |
| `vslnet-text` | Text | [vslnet-text_joint](checkpoints/vslnet-text_joint) |
| `vslnet-multi` | Text + audio | [vslnet-multi_joint](checkpoints/vslnet-multi_joint) |
| `qmsum-pointer-text` | Text | [qmsum-pointer-text_joint](checkpoints/qmsum-pointer-text_joint) |
| `qmsum-pointer-multi` | Text + audio | [qmsum-pointer-multi_joint](checkpoints/qmsum-pointer-multi_joint) |

Each directory contains the best dev checkpoint as `model.safetensors`, together
with `config.json` and `model_config.json`. The multimodal models use Whisper
large-v3 encoder layer 32 with `sent_ext_mean` pooling. W&B is disabled in the
provided configurations.

## Training

Edit the dataset paths in `config_train.yaml`, then run:

```bash
python train.py --config-file config_train.yaml
```

The example trains multimodal VSLNet on English and French Euronews, using BF16,
batch size 32, and early stopping with patience 2. The released checkpoints used
batch size 8 with 4 gradient accumulation steps (the same effective batch size
per device). Audio shuffling is disabled for the main experiments.
For Euronews, `base_dir` points to [SpeechTopSeg](https://github.com/sakshishukla1996/SpeechTopSeg)'s 
`additional_experiments/data`,
containing `euronews_<language>/topics/` and the `train.lst`, `val.lst`, and `test.lst`
split lists. For YTSeg, use `layout: flat` and point `base_dir` directly to the
directory containing `topics/` and the split lists. `asr_dir` points to the
preprocessing output containing `transcripts/` and `encodings/`; for multiple
Euronews languages, these directories must contain the outputs for all selected languages.

For QMSum, use `qmsum-pointer-multi` and remove `use_qgh`, which is VSLNet-specific.
`fusion_mode` only applies to `-multi` models; `acoustic_in_dim` applies to `-multi`
and `-audio` models. Text-only models do not need encoder-state files. Missing
input files cause recordings to be skipped.
Training saves the best model, configurations, and metrics under `output_dir`.

## Evaluation

Edit the dataset paths in `config_eval.yaml`, then run:

```bash
python eval.py --model-dir checkpoints/vslnet-multi_joint \
    --config-file config_eval.yaml --split test
```

Use any checkpoint directory from the table. The template evaluates the English
Euronews test split and overrides only `datasets` and `splits`; gold topic spans
are required. All other settings, including batch size, BF16, and W&B reporting,
are inherited from the checkpoint. The provided checkpoints enable BF16 and
disable W&B. Model settings are loaded from `model_config.json`.

Results are saved as `metrics.json` and `evaluation_config.json` under
`<model-dir>/evaluations/eval_<run-id>/`. Metrics include mean IoU, exact match, and
Recall@1 at IoU thresholds 0.3, 0.5, and 0.7, measured over sentence spans.

QMSum retains the experimental evaluation behavior: with `teacher_force_end: true`,
the default, gold start positions condition end predictions during evaluation.

## Inference

For an existing transcript and matching encoder states from preprocessing:

```bash
python infer.py --model-dir checkpoints/vslnet-multi_joint \
    --transcript /path/to/preprocessed/transcripts/recording.json \
    --encoder-states /path/to/preprocessed/encodings/recording.pt \
    --topic "Climate policy"
```

For a text-only checkpoint, omit `--encoder-states`. Transcripts must contain a
`sentences` list with `text`, `start`, and `end`; encoder-state rows must match these
sentences in order. Inference does not require dataset paths or gold labels.

To transcribe an audio file and run inference directly, also install the
[preprocessing dependencies and Punkt models](preprocessing/README.md):

```bash
python infer.py --model-dir checkpoints/vslnet-multi_joint \
    --audio /path/to/recording.wav --language en --topic "Climate policy"
```

This uses Whisper large-v3. For repeated queries, preprocess once and reuse the
saved files. Inference uses CUDA when available and float32 on CPU.

The script prints JSON with the topic, zero-based inclusive sentence indices,
timestamps in seconds, and selected text. Add `--output prediction.json` to save
the result. QMSum uses predicted start context during inference, so its predictions
can differ from its gold-conditioned evaluation behavior.


## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{freisinger-etal-2026-reusing,
    title = "Reusing Latent Speech Representations for Query-Conditioned Topic Localization in Transcripts",
    author = "Freisinger, Steffen  and
      Seeberger, Philipp  and
      Ranzenberger, Thomas  and
      Bocklet, Tobias  and
      Riedhammer, Korbinian",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Jessy  and
      Elliott, Desmond",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.2701/",
    doi = "10.18653/2026.emnlp-main.2701",
    pages = "61445--61458",
    ISBN = "979-8-89176-459-0"
}
```
