import torch, torchaudio
from pathlib import Path
from typing import Any
from dataclasses import dataclass, asdict
from datetime import datetime
import json
import argparse
import os
import warnings
import random

from speechbrain.lobes.models.huggingface_transformers.whisper import Whisper
from speechbrain.decoders.seq2seq import S2SWhisperGreedySearcher
import whisperx
import nltk

if __package__:
    from .utils import load_audio_mono
    from .vad import SileroVadSegmenter
else:
    from utils import load_audio_mono
    from vad import SileroVadSegmenter


ENCODER_LAYERS_TO_SAVE = [0, 4, 8, 12, 16, 20, 24, 28, 32]
ENCODER_STATE_VARIANTS = [
    "sent_mean", "sent_stddev", "sent_ext_mean", "sent_ext_stddev", "left_mean", "right_mean"
]


class SentenceSplitDetector:
    CODE_2_LANGUAGE = {
        "en": "english", "de": "german", "fr": "french", "es": "spanish", "pt": "portuguese", "it": "italian"
    }
    def __init__(self, language: str = "en"):
        full_language = self.CODE_2_LANGUAGE.get(language, language)
        self.sent_detector = nltk.tokenize.PunktTokenizer(full_language)

    def contains_sentence_boundary(self, text_1, text_2) -> bool:
        """Check if there is a sentence boundary in text_1 + text_2."""
        text = text_1.strip() + " " + text_2.strip()
        sents = self.sent_detector.tokenize(text)
        return len(sents) >= 2


def extend_intervals(
    intervals: list[tuple[float, float]], filepath: str
) -> list[tuple[float, float]]:
    """Fill all pauses between intervals by splitting each gap at its midpoint."""
    audio_info = torchaudio.info(filepath)
    total_duration = audio_info.num_frames / audio_info.sample_rate
    if not intervals:
        return []
    filled = []
    prev_end = 0.0
    for (s, e) in intervals:
        if s != prev_end:
            mid = (s + prev_end) / 2
            if filled:
                filled[-1] = (filled[-1][0], mid)
            s = mid
        filled.append((s, e))
        prev_end = e
    filled[0] = (0.0, filled[0][1])
    filled[-1] = (filled[-1][0], total_duration)
    return filled


def get_mean_stddev(
    encoder_states: torch.Tensor, start_frame: int, end_frame: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute mean and stddev over the time dimension for a slice of encoder states.

    encoder_states shape: [L, B, T, C]
    Returns mean, stddev each of shape [L, C].
    """
    enc_part = encoder_states[:, 0, start_frame:end_frame, :]  # [L, T_part, C]
    if enc_part.shape[1] == 0:
        raise ValueError("Cannot pool an empty encoder-frame interval.")
    mean = enc_part.mean(dim=1, keepdim=False).clone()          # [L, C]
    stddev = enc_part.std(dim=1, keepdim=False).clone() if enc_part.shape[1] > 1 else torch.zeros_like(mean)
    return mean, stddev


def create_encoder_states_for_sent(
    encoder_states: torch.Tensor, start_frame: int, end_frame: int, num_boundary_frames: int,
    save_all_state_variants: bool = False,
) -> dict[str, torch.Tensor]:
    """Extract mean/stddev statistics at and around sentence boundaries.

    encoder_states shape: [L, B, T, C]
    Returns dict of tensors each of shape [L, C].
    """
    num_frames = encoder_states.shape[2]
    nb = num_boundary_frames

    if not save_all_state_variants:
        enc_part = encoder_states[:, 0, max(0, start_frame - nb):min(num_frames, end_frame + nb), :]
        if enc_part.shape[1] == 0:
            raise ValueError("Cannot pool an empty encoder-frame interval.")
        return {"sent_ext_mean": enc_part.mean(dim=1, keepdim=False).clone()}

    sent_mean, sent_stddev = get_mean_stddev(
        encoder_states, max(0, start_frame), min(num_frames, end_frame)
    )
    sent_ext_mean, sent_ext_stddev = get_mean_stddev(
        encoder_states, max(0, start_frame - nb), min(num_frames, end_frame + nb)
    )
    left_mean, _ = get_mean_stddev(
        encoder_states, max(0, start_frame - nb), min(num_frames, start_frame + nb)
    )
    right_mean, _ = get_mean_stddev(
        encoder_states, max(0, end_frame - nb), min(num_frames, end_frame + nb)
    )
    return {
        "sent_mean": sent_mean, "sent_stddev": sent_stddev,
        "sent_ext_mean": sent_ext_mean, "sent_ext_stddev": sent_ext_stddev,
        "left_mean": left_mean,
        "right_mean": right_mean,
    }


def collect_audio_filepaths(audio_dir: Path, shuffle: bool) -> list[str]:
    """Return all audio files in audio_dir, optionally shuffled with a fixed seed."""
    suffixes = {".wav", ".mp3", ".flac"}
    filepaths = sorted(
        str(p) for p in audio_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in suffixes
    )
    filenames = set()
    for filepath in filepaths:
        stem = Path(filepath).stem
        if stem in filenames:
            raise ValueError(f"Duplicate audio filename stem '{stem}'. Process these directories separately.")
        filenames.add(stem)
    if shuffle:
        seed = 0
        print(f"Shuffling {len(filepaths)} audio filepaths with seed {seed}.", flush=True)
        random.seed(seed)
        random.shuffle(filepaths)
    return filepaths


@dataclass
class TranscriptorConfig:
    model_id: str = "openai/whisper-large-v3"
    language: str = "en"
    max_chunk_dur: float = 30.0  # seconds
    target_sr: int = 16000
    enc_float16: bool = True  # convert to float16 before saving
    num_boundary_frames: int = 64  # extra context frames around sentence boundaries
    save_all_state_variants: bool = False


class Transcriptor:

    def __init__(self, config: TranscriptorConfig):
        self.cfg = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.chunk_num_frames = int(self.cfg.max_chunk_dur * self.cfg.target_sr)

        self.vad_segmenter = SileroVadSegmenter()

        self.model = Whisper(
            source=config.model_id,
            save_path="whisper_cache",
            sampling_rate=config.target_sr,
            output_all_hiddens=True,
            language=config.language,
            task="transcribe",
        )
        self.model.tokenizer.set_prefix_tokens(language=config.language, task="transcribe", predict_timestamps=True)
        self.model.to(self.device)
        self.model.eval()

        last_encoder_layer = self.model.model.config.encoder_layers
        if config.save_all_state_variants:
            self.encoder_layers_to_save = [l for l in ENCODER_LAYERS_TO_SAVE if l <= last_encoder_layer]
            if last_encoder_layer not in self.encoder_layers_to_save:
                self.encoder_layers_to_save.append(last_encoder_layer)
            self.state_variants_to_save = ENCODER_STATE_VARIANTS
        else:
            self.encoder_layers_to_save = [last_encoder_layer]
            self.state_variants_to_save = ["sent_ext_mean"]

        self.searcher = S2SWhisperGreedySearcher(
            model=self.model,
            min_decode_ratio=0.0,
            max_decode_ratio=1.0,  # allow full length
            temperature=0.0,
            use_kv_cache=True,
            prefix=[self.model.timestamp_begin],  # force timestamps at start of chunk -- 50365 or "<|0.00|>"
        )
        self.searcher.to(self.device)

        self.alignment_model, self.alignment_metadata = whisperx.load_align_model(
            language_code=config.language, device=self.device
        )
        self.sentence_split_detector = SentenceSplitDetector(language=config.language)

    def __call__(self, filepath: str) -> tuple[list[dict[str, Any]], dict[int, dict[str, int]], dict[str, torch.Tensor]]:
        with warnings.catch_warnings(action="ignore"):
            speech_intervals = self.vad_segmenter(
                filepath, target_segment_dur=self.cfg.max_chunk_dur, max_segment_dur=self.cfg.max_chunk_dur
            )
        if not speech_intervals:
            return [], {}, {}
        intervals = extend_intervals(speech_intervals, filepath)
        wave = load_audio_mono(filepath, target_sr=self.cfg.target_sr)
        wave = wave.squeeze(0)
        all_segments = []
        all_enc_chunk = dict()
        all_enc_states = []
        chunk_intervals = []
        for start, end in intervals:
            start_frame = int(self.cfg.target_sr * start)
            end_frame = min(int(self.cfg.target_sr * end), wave.shape[0])
            # Extending intervals into pauses can exceed Whisper's chunk length.
            for chunk_start in range(start_frame, end_frame, self.chunk_num_frames):
                chunk_end = min(chunk_start + self.chunk_num_frames, end_frame)
                chunk_offset = start + (chunk_start - start_frame) / self.cfg.target_sr
                chunk_intervals.append((chunk_start, chunk_end, chunk_offset))
        for ch_id, (start_frame, end_frame, start) in enumerate(chunk_intervals):
            wave_chunk = wave[start_frame:end_frame]
            segments, enc = self._transcribe_chunk(wave_chunk)  # enc shape [33, 1, T, C]
            segments = self._split_to_sentences(segments)
            segments, seg_states = self._create_enriched_segments(segments, start, enc, ch_id)
            all_enc_states.extend(seg_states)
            all_segments.extend(segments)
            all_enc_chunk[ch_id] = {"wav_start_frame": start_frame, "wav_end_frame": end_frame}
        all_enc_states_joined = self._join_enc_states(all_enc_states)
        return all_segments, all_enc_chunk, all_enc_states_joined

    @torch.no_grad()
    def _transcribe_chunk(self, wave: torch.Tensor) -> tuple[list[dict[str, Any]], torch.Tensor]:
        if wave.shape[0] > self.chunk_num_frames:
            raise ValueError("Audio chunk exceeds Whisper's maximum chunk length.")
        wave = wave.to(self.device)
        inp = self.model.pad_or_trim(wave, length=self.chunk_num_frames)
        mel = self.model.log_mel_spectrogram(inp)
        mel = mel.unsqueeze(0).to(self.device)  # [1, n_mels, n_frames]
        enc = self.model.forward_encoder(mel)  # if output_all_hiddens=True: [L+1, B, T, C]

        wav_len = torch.tensor([1.0], device=self.device)    # full length
        hyps, _, _, _ = self.searcher(enc[-1], wav_len)     # returns list of token-id lists
        tok_ids = hyps[0]  # .cpu().numpy()
        text = self.model.tokenizer.decode(tok_ids, skip_special_tokens=True)
        wave_dur = wave.shape[0] / self.cfg.target_sr
        segments = [{"start": 0.0, "end": wave_dur, "text": text}]
        wave_np = wave.detach().float().cpu().numpy()
        enc = enc.detach().cpu()
        if self.cfg.enc_float16:
            enc = enc.to(torch.float16)
        if not text.strip():
            return [], enc
        aligned = whisperx.align(
            segments,
            self.alignment_model,
            self.alignment_metadata,
            wave_np,
            self.device,
            return_char_alignments=False
        )
        return aligned["segments"], enc  # enc shape [33, 1, T, C]

    def _create_enriched_segments(
            self, segments: list[dict[str, Any]], ts_begin: float, enc: torch.Tensor, enc_id: int
    ) -> tuple[list[dict[str, Any]], list[dict[str, torch.Tensor]]]:
        # enc shape: [L+1, B, T, C]
        num_encoder_frames = enc.shape[2]
        time_step = self.cfg.max_chunk_dur / num_encoder_frames
        enriched_segments = []
        all_sent_enc = []
        enc = enc[self.encoder_layers_to_save]
        for seg in segments:
            seg_start = ts_begin + seg["start"]
            seg_end = ts_begin + seg["end"]
            start_frame = min(int(seg["start"] / time_step), num_encoder_frames - 1)
            end_frame = min(int(seg["end"] / time_step) + 1, num_encoder_frames)
            sent_enc = create_encoder_states_for_sent(
                enc, start_frame, end_frame, self.cfg.num_boundary_frames, self.cfg.save_all_state_variants
            )
            all_sent_enc.append(sent_enc)
            words = []
            for word in seg.get("words") or []:
                word = dict(word)
                for key in ("start", "end"):
                    if word.get(key) is not None:
                        word[key] += ts_begin
                words.append(word)
            enriched_segments.append({
                "start": seg_start,
                "end": seg_end,
                "text": seg["text"],
                "enc_start_frame": start_frame,
                "enc_end_frame": end_frame,
                "enc_id": enc_id,
                "words": words
            })

        assert len(segments) == len(all_sent_enc)
        return enriched_segments, all_sent_enc

    def _join_enc_states(self, all_sent_enc: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        if not all_sent_enc:
            return {}
        num_sents = len(all_sent_enc)
        (num_layers, hidden_size) = all_sent_enc[0]["sent_ext_mean"].shape
        t_shape = (num_sents, hidden_size)
        dtype = torch.float16 if self.cfg.enc_float16 else all_sent_enc[0]["sent_ext_mean"].dtype
        all_states = {
            k: {l: torch.zeros(t_shape, dtype=dtype) for l in self.encoder_layers_to_save}
            for k in self.state_variants_to_save
        }
        for n, sent_enc in enumerate(all_sent_enc):
            for k, v in sent_enc.items():
                # v shape: [selected layers, C] - retain original layer ids in the output.
                for layer_idx, l in enumerate(self.encoder_layers_to_save):
                    all_states[k][l][n, :] = v[layer_idx, :].to(dtype)
        return all_states

    def _split_to_sentences(self, segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
        refined_split = []
        segments = [segment for segment in segments if segment["text"].strip()]
        for n, segment in enumerate(segments):
            naive_sent = segment["text"].strip()
            if not naive_sent:
                continue
            segment["words"] = segment.get("words") or []
            if n == 0:
                refined_split.append(segment)
                continue
            prev_sent = segments[n - 1]["text"].strip()
            if self.sentence_split_detector.contains_sentence_boundary(prev_sent, naive_sent):
                refined_split.append(segment)
            else:
                # add segment to previous segment
                refined_split[-1]["text"] += f" {naive_sent}"
                refined_split[-1]["end"] = segment["end"]
                refined_split[-1]["words"].extend(segment.get("words", []))
        return refined_split


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--audio-dir", type=Path, required=True, help="Path of data directory containing audio files.")
    parser.add_argument("-l", "--language", type=str, default="en",
                        help="Language code, e.g. en, de, fr, ...")
    parser.add_argument("--model-id", type=str, default="openai/whisper-large-v3",
                        help="Huggingface model id for whisper model")
    parser.add_argument("-o", "--output-dir", type=str, default="./out_transcription",)
    parser.add_argument("--shuffle", action="store_true", help="Shuffle audio files before processing.")
    parser.add_argument("--save-all-state-variants", action="store_true",
                        help="Save all six pooling variants and the original sampled encoder layers. "
                             "Default: only sent_ext_mean from the final encoder layer.")
    return parser.parse_args()


def main():
    args = get_args()

    assert os.path.isdir(args.audio_dir), f"Audio directory {args.audio_dir} not found."
    audio_filepaths = collect_audio_filepaths(args.audio_dir, args.shuffle)
    if not audio_filepaths:
        print(f"No audio files found in {args.audio_dir}.", flush=True)
        return

    config = TranscriptorConfig(model_id=args.model_id, language=args.language,
                               save_all_state_variants=args.save_all_state_variants)
    transcriptor = None

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    transcript_out_dir = out_dir / "transcripts"
    transcript_out_dir.mkdir(parents=True, exist_ok=True)
    encodings_out_dir = out_dir / "encodings"
    encodings_out_dir.mkdir(parents=True, exist_ok=True)
    config_path = out_dir / "config.json"
    if config_path.is_file():
        with open(config_path, encoding="utf-8") as inp:
            saved_config = json.load(inp)
        if any(saved_config.get(key) != value for key, value in asdict(config).items()):
            raise ValueError("Output directory contains a different preprocessing configuration. Use a new output directory.")
    elif any(transcript_out_dir.glob("*.json")) or any(encodings_out_dir.glob("*.pt")):
        raise ValueError("Output directory contains results without config.json. Use a new output directory.")

    print(f"Found {len(audio_filepaths)} audio files to process for language '{config.language}'\n.", flush=True)
    for audio_fp in audio_filepaths:
        base_fn = Path(audio_fp).stem
        transcript_path = transcript_out_dir / f"{base_fn}.json"
        encodings_path = encodings_out_dir / f"{base_fn}.pt"
        if transcript_path.is_file() and encodings_path.is_file():
            print(f"Skipping {audio_fp}, already done.", flush=True)
            continue

        if transcriptor is None:
            transcriptor = Transcriptor(config)
            with open(config_path, "w", encoding="utf-8") as outp:
                json.dump({**asdict(config),
                           "encoder_layers_to_save": transcriptor.encoder_layers_to_save,
                           "state_variants_to_save": transcriptor.state_variants_to_save},
                          outp, indent=2, ensure_ascii=False)

        print(f"Transcribing {audio_fp} ...", flush=True)
        try:
            sentences, enc_chunks, enc_states = transcriptor(audio_fp)
        except Exception as e:
            print(f"Error transcribing {audio_fp}, skipping. Error: {e}", flush=True)
            continue

        if not sentences:
            print(f"No sentences found (probably no speech contained) for {audio_fp}, skipping saving.", flush=True)
            continue

        current_date = datetime.now().isoformat()
        transcript = {"date": current_date, "sentences": sentences}
        enc_out = {"date": current_date, "enc_states": enc_states, "enc_chunks": enc_chunks}

        with open(transcript_path, "w", encoding="utf-8") as outp:
            json.dump(transcript, outp, ensure_ascii=False)

        torch.save(enc_out, encodings_path)


if __name__ == "__main__":
    main()
