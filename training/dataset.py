from __future__ import  annotations
from pathlib import Path
from typing import Any, Optional, Tuple
import hashlib
import random
import re
import string

import torch
from torch.utils.data import Dataset
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

from .utils import load_json_data


def load_datasets(
    datasets: dict[str, dict[str, Any]],
    splits: dict[str, list[str]],
    embed_model_id: str,
    load_encoder_states: bool = False,
    enc_layer_id: int | None = None,
    enc_variant: str = "sent_mean",
    encodings_dirname: str = "encodings",
    title_token_embeddings: bool = False,
    num_train_recordings: int | None = None,
    num_dev_recordings: int | None = None,
    num_test_recordings: int | None = None,
    sent_emb_cache: str | None = None,
    perturb: str | None = None,
    shuffle_audio_embeddings: bool = False,
    shuffle_seed: int = 0,
) -> tuple[SpeechTopSegDataset, SpeechTopSegDataset, SpeechTopSegDataset]:
    """
    Load train, dev and test datasets for topic localization training.
    Will include samples from the specified dataset splits.
    """
    if shuffle_audio_embeddings:
        print("Run experiment with shuffled audio embeddings.", flush=True)    
    all_train_samples: list[dict] = []
    all_dev_samples: list[dict] = []
    all_test_samples: list[dict] = []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embed_model = SentenceTransformer(embed_model_id, device=device)
    cached_samples: dict[Tuple[str, Optional[str]], dict[str, list[dict]]] = {}
    active_splits = {split_name for split_name in ("train", "dev", "test") if (splits or {}).get(split_name)}

    def _ensure_split_list_exists(dataset_id: str, list_filename: str) -> None:
        _, _, data_dir, _ = resolve_dataset_path(dataset_id, datasets)
        list_path = data_dir / list_filename
        if not list_path.is_file():
            raise FileNotFoundError(
                f"Split list file '{list_path}' for dataset '{dataset_id}' is missing."
            )

    def _load_dataset_samples(
        dataset_id: str,
    ) -> dict[str, list[dict]]:
        dataset_name, language, data_dir, asr_dir = resolve_dataset_path(dataset_id, datasets)
        cache_key = (dataset_name, language)
        if cache_key in cached_samples:
            return cached_samples[cache_key]

        assert data_dir.is_dir(), f"Data directory {data_dir} not found."
        assert asr_dir.is_dir(), f"Transcripts directory {asr_dir} not found."
        train_samples, dev_samples, test_samples = load_dataset_partition(
            data_dir,
            asr_dir,
            encodings_dirname,
            num_train_recordings,
            num_dev_recordings,
            num_test_recordings,
            active_splits=active_splits,
            load_encoder_states=load_encoder_states,
        )

        cached_samples[cache_key] = {
            "train": train_samples,
            "dev": dev_samples,
            "test": test_samples,
        }
        return cached_samples[cache_key]

    for dataset_id in (splits or {}).get("train", []):
        _ensure_split_list_exists(dataset_id, "train.lst")
        samples_by_split = _load_dataset_samples(dataset_id)
        all_train_samples.extend(samples_by_split["train"])
    for dataset_id in (splits or {}).get("dev", []):
        _ensure_split_list_exists(dataset_id, "val.lst")
        samples_by_split = _load_dataset_samples(dataset_id)
        all_dev_samples.extend(samples_by_split["dev"])
    for dataset_id in (splits or {}).get("test", []):
        _ensure_split_list_exists(dataset_id, "test.lst")
        samples_by_split = _load_dataset_samples(dataset_id)
        all_test_samples.extend(samples_by_split["test"])
    if sent_emb_cache is not None:
        train_cache, dev_cache, test_cache = load_sent_emb_cache(
            sent_emb_cache,
            embed_model_id,
            active_splits=active_splits,
        )
    else:
        train_cache, dev_cache, test_cache = None, None, None
    train_dataset = SpeechTopSegDataset(all_train_samples, embed_model, load_encoder_states,
                                        enc_layer_id, enc_variant, title_token_embeddings, train_cache, perturb,
                                        shuffle_audio_embeddings, shuffle_seed)
    print(f"Total train samples: {len(train_dataset)}", flush=True)
    dev_dataset = SpeechTopSegDataset(all_dev_samples, embed_model, load_encoder_states,
                                      enc_layer_id, enc_variant, title_token_embeddings, dev_cache, perturb,
                                      shuffle_audio_embeddings, shuffle_seed)
    print(f"Total dev samples: {len(dev_dataset)}", flush=True)
    test_dataset = SpeechTopSegDataset(all_test_samples, embed_model, load_encoder_states,
                                       enc_layer_id, enc_variant, title_token_embeddings, test_cache, perturb,
                                       shuffle_audio_embeddings, shuffle_seed)
    print(f"Total test samples: {len(test_dataset)}", flush=True)
    return train_dataset, dev_dataset, test_dataset


def load_sent_emb_cache(
    cache_dir_path: str,
    embed_model_id: str,
    active_splits: set[str] | None = None,
) -> tuple[dict | Path | None, dict | Path | None, dict | Path | None]:

    def _load_cache_file_if_exists(fp: Path) -> dict | Path:
        if fp.is_file():
            cache_data = torch.load(fp, map_location="cpu")
            print(f"- Loaded sentence embedding cache from file '{fp}'.", flush=True)
            return cache_data
        print(f"- Sentence embedding cache file '{fp}' not found. "
              f"Will compute embeddings on-the-fly and save.", flush=True)
        return fp

    cache_dir_path = Path(cache_dir_path)
    embed_model_id = embed_model_id.replace("/", "__")
    cache_dir_path = cache_dir_path / embed_model_id
    if active_splits is None:
        active_splits = {"train", "dev", "test"}
    train_fp = cache_dir_path / "train.pt"
    dev_fp = cache_dir_path / "dev.pt"
    test_fp = cache_dir_path / "test.pt"
    if not cache_dir_path.is_dir():
        print("Sentence embedding cache directory not found. Will compute embeddings on-the-fly and save.", flush=True)
        cache_dir_path.mkdir(parents=True, exist_ok=True)
        return (
            train_fp if "train" in active_splits else None,
            dev_fp if "dev" in active_splits else None,
            test_fp if "test" in active_splits else None,
        )
    print(f"Looking for for sentence embedding cache files in '{cache_dir_path}'...", flush=True)
    train_cache = _load_cache_file_if_exists(train_fp) if "train" in active_splits else None
    dev_cache = _load_cache_file_if_exists(dev_fp) if "dev" in active_splits else None
    test_cache = _load_cache_file_if_exists(test_fp) if "test" in active_splits else None
    return train_cache, dev_cache, test_cache


def load_set_ids(data_lang_dir: Path, set: str) -> list[str]:
    list_path = data_lang_dir / f"{set}.lst"
    if not list_path.is_file():
        print(f"Warning: split list file '{list_path}' not found; returning empty list.", flush=True)
        return []
    with open(list_path, "r") as inp:
        ids = [line.strip() for line in inp.readlines() if line.strip()]
    return sorted(ids)  # ensure consistent order - always same subset used


def load_set_samples(topics_dir: Path, encodings_dir: Path, transcripts_dir: Path, ids: list[str],
                     load_encoder_states: bool = True) -> list[dict]:
    samples = []
    for _id in ids:
        sample = {
            "id": _id,
            "topic_fp": topics_dir / f"{_id}.json",
            "encoding_fp": encodings_dir / f"{_id}.pt",
            "transcript_fp": transcripts_dir / f"{_id}.json"
        }
        required_files = [sample["topic_fp"], sample["transcript_fp"]]
        if load_encoder_states:
            required_files.append(sample["encoding_fp"])
        if not all(fp.is_file() for fp in required_files):
            continue
        samples.append(sample)
    return samples


def resolve_dataset_path(
    dataset_id: str,
    datasets_config: dict[str, dict[str, Any]],
) -> tuple[str, Optional[str], Path, Path]:
    if ":" in dataset_id:
        name, language = dataset_id.split(":", 1)
        dataset_name = name.strip()
        dataset_language = language.strip()
    else:
        dataset_name = dataset_id.strip()
        dataset_language = None
    if dataset_name not in datasets_config:
        raise ValueError(f"Unknown dataset id '{dataset_id}'.")
    dataset_cfg = datasets_config[dataset_name]
    base_dir = Path(dataset_cfg["base_dir"])
    asr_dir = Path(dataset_cfg["asr_dir"])
    layout = str(dataset_cfg.get("layout", "")).lower()
    if layout == "euronews":
        if not dataset_language:
            raise ValueError(f"Dataset '{dataset_name}' requires a language for euronews layout.")
        data_dir = base_dir / f"euronews_{dataset_language}"
    elif layout == "flat":
        data_dir = base_dir
    else:
        raise ValueError(f"Unknown dataset layout '{layout}' for dataset '{dataset_name}'.")
    return dataset_name, dataset_language, data_dir, asr_dir


def load_dataset_partition(
    data_dir: Path,
    asr_dir: Path,
    encodings_dirname: str = "encodings",
    num_train_recordings: int | None = None,
    num_dev_recordings: int | None = None,
    num_test_recordings: int | None = None,
    active_splits: set[str] | None = None,
    load_encoder_states: bool = True,
):
    if active_splits is None:
        active_splits = {"train", "dev", "test"}
    topics_dir = data_dir / "topics"
    encodings_dir = asr_dir / encodings_dirname
    print(f"Loading encodings from dirname '{encodings_dir}'.", flush=True)
    transcripts_dir = asr_dir / "transcripts"

    train_ids = load_set_ids(data_dir, "train") if "train" in active_splits else []
    dev_ids = load_set_ids(data_dir, "val") if "dev" in active_splits else []
    test_ids = load_set_ids(data_dir, "test") if "test" in active_splits else []

    train_samples = load_set_samples(topics_dir, encodings_dir, transcripts_dir, train_ids, load_encoder_states) if "train" in active_splits else []
    if num_train_recordings is not None:
        train_samples = train_samples[:num_train_recordings]
    dev_samples = load_set_samples(topics_dir, encodings_dir, transcripts_dir, dev_ids, load_encoder_states) if "dev" in active_splits else []
    if num_dev_recordings is not None:
        dev_samples = dev_samples[:num_dev_recordings]
    test_samples = load_set_samples(topics_dir, encodings_dir, transcripts_dir, test_ids, load_encoder_states) if "test" in active_splits else []
    if num_test_recordings is not None:
        test_samples = test_samples[:num_test_recordings]
    print(f"- Dataset partition: Loaded {len(train_samples)} train, {len(dev_samples)} dev, "
          f"and {len(test_samples)} test recordings.", flush=True)
    return train_samples, dev_samples, test_samples


def _get_topic_for_interval(start: float, end: float, topics: list[dict]) -> list[str]:
    assigned_topics = []
    for topic in topics:
        t_start = topic["start"]
        t_end = topic["end"]
        t_title = topic["title"]
        if not (end <= t_start or start >= t_end):
            assigned_topics.append(t_title)
    return assigned_topics


def sent_belongs_to_topic(sent_start: float, sent_end: float, topic_start: float, topic_end: float) -> bool:
    # Returns true if sentence overlaps at least 50 % with topic span
    overlap_start = max(sent_start, topic_start)
    overlap_end = min(sent_end, topic_end)
    if overlap_start >= overlap_end:
        return False
    overlap_dur = overlap_end - overlap_start
    sent_dur = sent_end - sent_start
    return overlap_dur / sent_dur >= 0.5


def load_and_normalize_topics(data: dict) -> list[dict]:
    def _is_valid_topic_title(_title: str) -> bool:
        if not _title.strip():
            return False
        if _title.startswith("<Untitled Chapter") or _title == "Intro":
            return False
        return True

    topics = data.get("chapters")
    if topics is None:
        topics = data.get("topics")
    if not topics:
        return None
    topics = sorted(topics, key=lambda t: t["start_time"])
    valid_topics = []
    for topic in topics:
        title = topic.get("title")
        if title is None:
            # AMI dataset has different fields
            name = (topic.get("name") or "").strip()
            description = (topic.get("description") or "").strip()
            other_description = (topic.get("other_description") or "").strip()
            title = name if name else (description if description else other_description)
        if _is_valid_topic_title(title):
            title = title.capitalize()
            valid_topics.append(
                {"title": title, "start_time": topic["start_time"], "end_time": topic["end_time"]}
            )
        if "topics" in topic:
            # recursively load subtopics
            subtopics = load_and_normalize_topics(topic)
            for st in (subtopics or []):
                combined_title = f"{title}: {st['title']}" if title else st["title"]
                valid_topics.append(
                    {"title": combined_title, "start_time": st["start_time"], "end_time": st["end_time"]}
                )
    valid_topics.sort(key=lambda t: t["start_time"])
    return valid_topics


def _get_start_end_idx(topic: dict, sentences: list) -> tuple[int | None, int | None]:
    start_idx, end_idx = None, None
    for n, sentence in enumerate(sentences):
        if sent_belongs_to_topic(sentence["start"], sentence["end"], topic["start_time"], topic["end_time"]):
            if start_idx is None:
                start_idx = n
            end_idx = n
    return start_idx, end_idx


def load_topic_spans(topic_data: dict, transcript_data: dict) -> dict | None:
    sentences = transcript_data["sentences"]
    topics = load_and_normalize_topics(topic_data)
    if not topics or not sentences:
        if not topics:
            print("Warning: No valid topics found in topic data.", flush=True)
        return None
    all_samples = []
    for topic in topics:
        start_idx, end_idx = _get_start_end_idx(topic, sentences)
        if start_idx is None:
            # topic interval can be before first sent or after last sent, in that case we skip it
            continue
        sample = {"title": topic["title"], "start_position": start_idx, "end_position": end_idx}
        all_samples.append(sample)
    if not all_samples:
        print("Warning: No valid topic spans could be assigned to sentences based on timestamps.", flush=True)
        return None

    all_sentences = [s["text"] for s in sentences]
    sent_enc_addresses = [
        {"enc_id": s["enc_id"], "start": s["enc_start_frame"], "end": s["enc_end_frame"]} for s in sentences
    ]
    return {"sentences": all_sentences, "topic_spans": all_samples, "sent_enc_addresses": sent_enc_addresses}


def embed_sentences(sentences: list[str], model: SentenceTransformer, token_embeddings: bool = False, is_query: bool = False) -> torch.Tensor:
    output_value = "token_embeddings" if token_embeddings else "sentence_embedding"
    base_model = (model.model_card_data.base_model or "").lower()
    if is_query and "qwen3" in base_model:
        # If we use qwen3 embedding, we pass `prompt_name=query` for queries as suggested in model card
        embeddings = model.encode(sentences, convert_to_tensor=True, output_value=output_value, prompt_name="query")
    elif "e5" in base_model:
        # encoding with `normalize_embeddings=True` as suggested by model card
        embeddings = model.encode(sentences, convert_to_tensor=True, output_value=output_value, normalize_embeddings=True)
    else:
        embeddings = model.encode(sentences, convert_to_tensor=True, output_value=output_value)
    if isinstance(embeddings, list):
        embeddings = [e.detach().cpu().clone().to(torch.bfloat16) for e in embeddings]
    else:
        embeddings = embeddings.detach().cpu().to(torch.bfloat16)
    return embeddings


def seed_from_string(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16) % (2**32)


def _perturb_word(word: str, rng: random.Random, operation: str) -> str:
    """Apply one character-level typo to a single word."""
    if len(word) < 4:
        return word

    letters = string.ascii_lowercase

    if operation == "deletion":
        # delete one internal character if possible
        idx = rng.randrange(1, len(word) - 1) if len(word) > 4 else rng.randrange(len(word))
        return word[:idx] + word[idx + 1:]

    if operation == "insertion":
        idx = rng.randrange(1, len(word))  # insert inside/near word, not before first char
        char = rng.choice(letters)
        return word[:idx] + char + word[idx:]

    if operation == "substitution":
        idx = rng.randrange(1, len(word) - 1) if len(word) > 4 else rng.randrange(len(word))
        old = word[idx]
        if old.isalpha():
            candidates = letters.replace(old.lower(), "")
            new = rng.choice(candidates)
            if old.isupper():
                new = new.upper()
        else:
            new = rng.choice(letters)
        return word[:idx] + new + word[idx + 1:]

    raise ValueError(f"Unknown operation: {operation}")


def insert_typo(titles: list[str], video_id: str) -> list[str]:
    operations = ["deletion", "insertion", "substitution"]
    titles_adapted = []

    # Matches words while preserving surrounding punctuation/spacing.
    word_pattern = re.compile(r"\b[\wÀ-ÿ]{4,}\b", flags=re.UNICODE)

    for n, title in enumerate(titles):
        title_id = f"{video_id}_{n}"
        rng = random.Random(seed_from_string(title_id))

        matches = list(word_pattern.finditer(title))

        # Prefer alphabetic words, avoid pure numbers.
        candidates = [
            m for m in matches
            if any(ch.isalpha() for ch in m.group(0)) and not m.group(0).isdigit()
        ]

        if not candidates:
            titles_adapted.append(title)
            continue

        selected_op = rng.choice(operations)
        selected_match = rng.choice(candidates)

        word = selected_match.group(0)
        perturbed_word = _perturb_word(word, rng, selected_op)

        title_adapted = (
            title[:selected_match.start()]
            + perturbed_word
            + title[selected_match.end():]
        )

        titles_adapted.append(title_adapted)

    return titles_adapted


LANG_2_MODE_2_TEMPLATE = {
    "en": {
        "short_template": "Find the part about {}.",
        "long_template": "I am looking for information about {}."
    },
    "fr": {
        "short_template": "Trouvez la partie sur {}.",
        "long_template": "Je cherche des informations sur {}."
    },
    "es": {
        "short_template": "Encuentra la parte sobre {}.",
        "long_template": "Estoy buscando información sobre {}."
    },
    "pt": {
        "short_template": "Encontre a parte sobre {}.",
        "long_template": "Estou procurando informações sobre {}."
    },
    "it": {
        "short_template": "Trova la parte su {}.",
        "long_template": "Sto cercando informazioni su {}."
    },
    "de": {
        "short_template": "Finde den Abschnitt über {}.",
        "long_template": "Ich suche nach Informationen über {}."
    }
}


def detect_language(fp: Path):
    parent_dir = fp.parent
    dir_path = str(parent_dir)
    if "SpeechTopSeg" in dir_path:
        euro_dir = parent_dir.parent
        lang = euro_dir.stem.split("_")[1]
        return lang
    if "ytseg" in dir_path:
        return "en"
    if "videoaula" in dir_path:
        return "pt"
    if "ami" in dir_path:
        return "en"
    return None


class SpeechTopSegDataset(Dataset):
    """Dataset for topic/chapter localization in the SpeechTopSegDataset."""

    def __init__(self, sample_data: list[dict], embed_model: SentenceTransformer, load_encoder_states: bool = False,
                 enc_layer_id: int | None = None, enc_variant: str = "sent_mean", title_token_embeddings: bool = False,
                 sent_emb_cache: dict | Path | None = None, perturb: str | None = None,
                 shuffle_audio_embeddings: bool = False, shuffle_seed: int = 0):
        self.load_encoder_states = load_encoder_states
        self.enc_layer_id = enc_layer_id
        self.enc_variant = enc_variant
        self.shuffle_audio_embeddings = shuffle_audio_embeddings
        self.shuffle_seed = shuffle_seed
        self.epoch = 0
        self._audio_permutations: dict[str, torch.Tensor] = {}
        if self.load_encoder_states and self.enc_layer_id is None:
            raise ValueError("If load_encoder_states is True, enc_layer_id must be specified.")
        self.samples: list[dict] = []
        self.vid_id_2_sent_embeddings = sent_emb_cache if isinstance(sent_emb_cache, dict) else dict()
        self.vid_id_2_sent_audio_enc = dict()
        if self.load_encoder_states:
            self.vid_id_2_enc_addresses = dict()
        sample_data.sort(key=lambda x: x["id"])  # ensure consistent order
        for s_data in sample_data:
            if not Path(s_data["transcript_fp"]).is_file() or not Path(s_data["topic_fp"]).is_file():
                continue
            if load_encoder_states and not Path(s_data["encoding_fp"]).is_file():
                continue
            transcript = load_json_data(s_data["transcript_fp"])
            topics = load_json_data(s_data["topic_fp"])
            vid_samples = load_topic_spans(topics, transcript)
            if vid_samples is None:
                continue
            video_id = s_data["id"]
            vid_samples["id"] = video_id
            if video_id not in self.vid_id_2_sent_embeddings:
                s_texts = [s.strip() for s in vid_samples["sentences"]]
                sent_embeddings = embed_sentences(s_texts, embed_model)
                self.vid_id_2_sent_embeddings[video_id] = sent_embeddings
            if self.load_encoder_states:
                audio_enc = load_sent_enc_states(s_data["encoding_fp"], self.enc_layer_id, self.enc_variant)
                self.vid_id_2_sent_audio_enc[video_id] = audio_enc
            titles = [t["title"].strip() for t in vid_samples["topic_spans"]]
            if perturb is not None:
                language = detect_language(s_data["topic_fp"])
                if language is None:
                    raise ValueError(f"Language detected for fp {s_data['topic_fp']} failed.")
                if perturb == "typo":
                    titles = insert_typo(titles, video_id)
                else:
                    template = LANG_2_MODE_2_TEMPLATE[language][perturb]
                    titles = [template.format(title) for title in titles]
            # if title_token_embeddings is set, title_embeddings is a list of (Num_tokens, Dim) tensors
            title_embeddings = embed_sentences(titles, embed_model, token_embeddings=title_token_embeddings, is_query=True)

            for i, span_sample in enumerate(vid_samples["topic_spans"]):
                span_sample["video_id"] = video_id
                span_sample["title_embedding"] = title_embeddings[i]  # shape (Dim,) or (Num_tokens, Dim)
                span_sample["id"] = f"{video_id}_topic-{i}_{span_sample['title']}"
                self.samples.append(span_sample)
        if sent_emb_cache is not None and isinstance(sent_emb_cache, Path):
            # for vid in self.vid_id_2_sent_embeddings:
            #     self.vid_id_2_sent_embeddings[vid] = self.vid_id_2_sent_embeddings[vid].to(torch.bfloat16)
            torch.save(self.vid_id_2_sent_embeddings, sent_emb_cache)
            print(f"Saved semantic sentence embeddings to cache file '{sent_emb_cache}'.", flush=True)
        # Check the max seq length of the videos (num sentences)
        s_lens = []
        for v_id, se in self.vid_id_2_sent_embeddings.items():
            num_sents = se.shape[0]
            s_lens.append(num_sents)
        max_s_len = max(s_lens) if s_lens else 0
        print(f"- Max num sentences in a video: {max_s_len}", flush=True)
        print(f"- Average num sentences in a video: {sum(s_lens)/len(s_lens) if s_lens else 0:.2f}", flush=True)
        # do the same for the title embeddings if token embeddings are used
        if title_token_embeddings:
            t_lens = []
            for sample in self.samples:
                t_emb = sample["title_embedding"]
                num_tokens = t_emb.shape[0]
                t_lens.append(num_tokens)
            max_t_len = max(t_lens) if t_lens else 0
            print(f"- Max num tokens in a title: {max_t_len}", flush=True)
            print(f"- Average num tokens in a title: {sum(t_lens)/len(t_lens) if t_lens else 0:.2f}", flush=True)

    def set_epoch(self, epoch: int) -> None:
        if epoch != self.epoch:
            self.epoch = epoch
            self._audio_permutations.clear()

    def set_audio_shuffle_seed(self, shuffle_seed: int) -> None:
        self.shuffle_seed = shuffle_seed
        self._audio_permutations.clear()

    def _get_audio_permutation(self, video_id: str, num_sentences: int) -> torch.Tensor:
        if video_id in self._audio_permutations:
            return self._audio_permutations[video_id]

        if num_sentences < 2:
            permutation = torch.arange(num_sentences)
        else:
            generator = torch.Generator()
            generator.manual_seed(seed_from_string(f"{self.shuffle_seed}:{video_id}:{self.epoch}"))
            sentence_ids = torch.arange(num_sentences)
            while True:
                permutation = torch.randperm(num_sentences, generator=generator)
                if not torch.any(permutation == sentence_ids):
                    break

        self._audio_permutations[video_id] = permutation
        return permutation

    def __getitem__(self, idx) -> dict[str, Any]:
        sample = self.samples[idx]
        sent_embs = self.vid_id_2_sent_embeddings[sample["video_id"]]
        out = {
            "context_embs": sent_embs,
            "query_embs": sample["title_embedding"],
            "start_position": sample["start_position"],
            "end_position": sample["end_position"],
        }
        if self.load_encoder_states:
            enc = self.vid_id_2_sent_audio_enc[sample["video_id"]]
            if self.shuffle_audio_embeddings:
                permutation = self._get_audio_permutation(sample["video_id"], enc.shape[0])
                enc = enc[permutation]
            out["audio_states"] = enc
        return out
    
    def __len__(self):
        return len(self.samples)


def load_sent_enc_states(enc_filepath: str, layer_id: int = 16, variant: str = "sent_mean"):
    data = torch.load(enc_filepath, map_location="cpu")
    return select_sent_enc_states(data, layer_id, variant)


def select_sent_enc_states(data: dict, layer_id: int = 16, variant: str = "sent_mean"):
    def _get_sent_enc_state(v: str):
        t = data["enc_states"][v.strip()][layer_id].clone().to(torch.bfloat16)
        return torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)

    if "+" in variant:
        variants = variant.split("+")
        enc_states = [_get_sent_enc_state(var) for var in variants]
        return torch.mean(torch.stack(enc_states, dim=0), dim=0)
    if "|" in variant:
        variants = variant.split("|")
        enc_states = [_get_sent_enc_state(var) for var in variants]
        return torch.cat(enc_states, dim=-1)
    return _get_sent_enc_state(variant)


def load_sent_enc_states_old(enc_addresses: dict, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
        stacked_enc:  (T, L_max, D) float32  # per-sentence frame features
        attn_mask:    (T, L_max)    long     # 1=valid frame, 0=pad
    """
    # Always load on CPU to avoid device mismatch in dataloader workers
    encodings = torch.load(enc_addresses["encoding_fp"], map_location="cpu")
    enc_states = encodings["enc_states"]

    enc_out: list[torch.Tensor] = []
    for s in enc_addresses["sentences"]:
        enc_chunk = enc_states[s["enc_id"]]
        # shape: (Num_vid_frames, D)
        layer_chunk = enc_chunk["layer_states"][layer_id]
        # slice for this sentence; note: end is exclusive (python slice)
        sent_enc = layer_chunk[s["start"]:s["end"], :]   # (L_i, D)
        enc_out.append(sent_enc)

    # Handle edge case: no sentences
    T = len(enc_out)
    if T == 0:
        # Return minimal tensors to avoid zero-dim issues
        return torch.zeros((0, 1, 1), dtype=torch.float32), torch.zeros((0, 1), dtype=torch.long)

    # Per-sentence frame lengths and feature dim
    lens = [e.shape[0] for e in enc_out]
    D = enc_out[0].shape[1] if lens[0] > 0 else next(d for e in enc_out if e.numel() > 0 for d in [e.shape[1]])
    L_max = max(max(lens), 1)  # avoid zero-size dimension

    stacked_enc = torch.zeros((T, L_max, D), dtype=torch.float32)
    attention_mask = torch.zeros((T, L_max), dtype=torch.long)

    for i, e in enumerate(enc_out):
        Li = e.shape[0]
        if Li == 0:
            # If no frames aligned to this sentence, leave zeros; keep mask row all-zeros
            continue
        stacked_enc[i, :Li, :] = e
        attention_mask[i, :Li] = 1

    return stacked_enc, attention_mask


def load_sent_enc_states_old_2(enc_addresses: dict, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    encodings = torch.load(enc_addresses["encoding_fp"])
    encodings = encodings["enc_states"]
    enc_out = []
    for s in enc_addresses["sentences"]:
        enc_chunk = encodings[s["enc_id"]]
        layer_chunk = enc_chunk["layer_states"][layer_id]  # (Num_vid_frames, Dim)
        sent_enc = layer_chunk[s["start"]:s["end"], :]  # (Num_sent_frames, Dim)
        enc_out.append(sent_enc)
    max_len = max([e.shape[0] for e in enc_out])
    stacked_enc = torch.zeros((len(enc_out), max_len), dtype=torch.float32)
    attention_mask = torch.zeros((len(enc_out),), dtype=torch.long)
    return stacked_enc, attention_mask
