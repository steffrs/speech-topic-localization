import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import torch
from sentence_transformers import SentenceTransformer

from eval import _build_model, _load_config, _load_model_metadata, _load_model_weights, _resolve_checkpoint_path
from training.collate import VSLNetCollator
from training.dataset import embed_sentences, load_sent_enc_states, select_sent_enc_states
from training.decode import decode_best_spans


def infer(args: argparse.Namespace) -> dict:
    cfg, _ = _load_config(args.model_dir, None)
    metadata = _load_model_metadata(args.model_dir)
    model, model_id, _ = _build_model(cfg, metadata, {})
    use_audio = metadata.get("load_audio_encodings", model_id.endswith(("-multi", "-audio")))
    if use_audio and args.transcript and args.encoder_states is None:
        raise ValueError(f"Model '{model_id}' requires --encoder-states with --transcript.")
    _load_model_weights(model, _resolve_checkpoint_path(args.model_dir))

    if args.audio:
        from preprocessing.transcribe_whisper import Transcriptor, TranscriptorConfig

        config = TranscriptorConfig(
            language=args.language,
            save_all_state_variants=use_audio and (cfg.enc_layer_id != 32 or cfg.enc_variant != "sent_ext_mean"),
        )
        transcriptor = Transcriptor(config)
        sentences, _, enc_states = transcriptor(str(args.audio))
        del transcriptor
    else:
        with args.transcript.open("r", encoding="utf-8") as inp:
            sentences = json.load(inp).get("sentences", [])

    if not sentences:
        raise ValueError("No transcribed sentences found.")
    if any(not {"text", "start", "end"}.issubset(sentence) for sentence in sentences):
        raise ValueError("Each transcript sentence must contain text, start, and end.")
    texts = [sentence["text"].strip() for sentence in sentences]
    if not any(texts):
        raise ValueError("No transcribed text found.")

    audio_states = None
    if use_audio:
        try:
            if args.audio:
                audio_states = select_sent_enc_states({"enc_states": enc_states}, cfg.enc_layer_id, cfg.enc_variant)
            else:
                audio_states = load_sent_enc_states(args.encoder_states, cfg.enc_layer_id, cfg.enc_variant)
        except KeyError as exc:
            raise ValueError(f"Missing encoder layer {cfg.enc_layer_id} or pooling variant '{cfg.enc_variant}'.") from exc
        if audio_states.ndim != 2 or audio_states.shape[0] != len(sentences):
            raise ValueError("Encoder states must have shape [number of transcript sentences, feature dimension].")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embed_model = SentenceTransformer(cfg.embed_model_id, device=device)
    topic = args.topic.strip().capitalize()
    sample = {
        "context_embs": embed_sentences(texts, embed_model),
        "query_embs": embed_sentences([topic], embed_model, token_embeddings=cfg.title_token_embeddings, is_query=True)[0],
    }
    del embed_model
    if use_audio:
        sample["audio_states"] = audio_states

    use_bf16 = device == "cuda" and cfg.bf16
    use_fp16 = device == "cuda" and cfg.fp16 and not use_bf16
    collator = VSLNetCollator(feature_dtype=torch.bfloat16 if use_bf16 else torch.float32)
    batch = {key: value.to(device) for key, value in collator([sample]).items()}
    model.to(device).eval()
    with torch.inference_mode(), torch.autocast(
        device_type=device,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        enabled=use_bf16 or use_fp16,
    ):
        outputs = model(**batch)
    pred_start, pred_end, _ = decode_best_spans(
        outputs["start_logits"].float(), outputs["end_logits"].float(),
        attention_mask=batch["attention_mask"], max_span=cfg.max_span,
    )
    start, end = pred_start.item(), pred_end.item()
    return {
        "topic": topic,
        "start_sentence": start,
        "end_sentence": end,
        "start_time": sentences[start]["start"],
        "end_time": sentences[end]["end"],
        "text": " ".join(texts[start:end + 1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Localize a topic in one recording.")
    parser.add_argument("--model-dir", type=Path, required=True, help="Model directory used by eval.py.")
    parser.add_argument("--topic", type=str, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--transcript", type=Path, help="JSON transcript with sentence text, start, and end.")
    inputs.add_argument("--audio", type=Path, help="Audio file to transcribe with Whisper large-v3.")
    parser.add_argument("--encoder-states", type=Path, help="Matching preprocessing .pt file; required for models using audio with --transcript.")
    parser.add_argument("--language", choices=("en", "de", "es", "fr", "it", "pt"), default="en", help="Language for --audio (default: en).")
    parser.add_argument("--output", type=Path, help="Optional path to save the JSON prediction.")
    args = parser.parse_args()

    if not args.topic.strip():
        parser.error("--topic must not be empty.")
    if args.audio and args.encoder_states:
        parser.error("--encoder-states is only used with --transcript.")
    for path in (args.transcript, args.audio, args.encoder_states):
        if path is not None and not path.is_file():
            parser.error(f"Input file not found: {path}")

    try:
        with redirect_stdout(sys.stderr):
            prediction = infer(args)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    result = json.dumps(prediction, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
