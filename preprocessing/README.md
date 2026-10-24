## Setup

Use Python 3.12. Run all commands from the repository root:

```bash
python -m pip install -r preprocessing/requirements.txt
python -m nltk.downloader punkt_tab
```

Models are downloaded on the first run. A CUDA GPU is recommended; CPU is supported.

## Whisper transcription and encoder states

```bash
python preprocessing/transcribe_whisper.py \
    --audio-dir /path/to/audio \
    --language en \
    --output-dir /path/to/preprocessed/euronews_en
```

The script recursively processes WAV, MP3, and FLAC files. Supported languages:
`en`, `de`, `es`, `fr`, `it`, `pt`. Use a separate output directory per language.
Input filenames must have unique stems.

Outputs are `transcripts/<recording>.json` (sentences with timestamps in seconds)
and `encodings/<recording>.pt` under `--output-dir`. Completed recordings are skipped.
For multilingual training, combine the transcript and encoding files in one `asr_dir`.

By default, Whisper large-v3 saves only encoder layer 32 with `sent_ext_mean`
pooling, as used by the main models. Add `--save-all-state-variants` to save all
pooling variants at the sampled encoder layers.

## Euronews topic titles

Download YouTube chapter titles and timestamps using a local
[SpeechTopSeg](https://github.com/sakshishukla1996/SpeechTopSeg) checkout:

```bash
python preprocessing/download_euronews_topics.py \
    --speech-top-seg-repo /path/to/SpeechTopSeg
```

All six languages are processed by default. Add `--languages en de` to select a
subset, or `--cookies /path/to/cookies.txt` for a Netscape-format cookies file.

Outputs are saved under
`SpeechTopSeg/additional_experiments/data/euronews_<language>/topics/<video_id>.json`.
Valid existing files are skipped; failures are recorded in `topics_download.log`
and retried on the next run.
