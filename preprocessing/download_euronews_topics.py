import argparse
import glob
import json
import math
import os
import tempfile
from datetime import datetime, UTC
from tqdm import tqdm

import yt_dlp
from yt_dlp.utils import DownloadError


def normalize_chapters(chapters, duration):
    if not chapters:
        return []

    norm = []
    for i, ch in enumerate(chapters):
        start = ch.get("start_time")
        title = ch.get("title")

        end = ch.get("end_time")
        if end is None:
            if i + 1 < len(chapters):
                end = chapters[i + 1].get("start_time")
            elif duration is not None:
                end = float(duration)

        item = {"start_time": start, "title": title}
        if end is not None:
            item["end_time"] = end
        norm.append(item)

    return norm


def extract_topic_json(info):
    title = info.get("title")  # main title
    chapters = normalize_chapters(info.get("chapters"), info.get("duration"))

    return {
        "title": title,
        "chapters": chapters,
        "description": info.get("description"),
        "tags": info.get("tags") or [],
        "duration": info.get("duration"),
        "upload_date": info.get("upload_date"),
    }


def valid_chapters(chapters):
    return isinstance(chapters, list) and bool(chapters) and all(
        isinstance(ch, dict)
        and isinstance(ch.get("title"), str) and bool(ch["title"].strip())
        and isinstance(ch.get("start_time"), (int, float))
        and isinstance(ch.get("end_time"), (int, float))
        and math.isfinite(ch["start_time"]) and math.isfinite(ch["end_time"])
        and 0 <= ch["start_time"] < ch["end_time"]
        for ch in chapters
    )


def log_line(log_path, msg):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    ts = datetime.now(UTC).isoformat(timespec="seconds")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] {msg}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speech-top-seg-repo", type=str, required=True,
                        help="Path to the SpeechTopSeg repository root, e.g. /path/to/SpeechTopSeg.")
    parser.add_argument("--cookies", type=str,
                        help="Optional path to a cookies.txt file.")
    languages = ["de", "en", "es", "fr", "it", "pt"]
    parser.add_argument("--languages", nargs="+", choices=languages, default=languages,
                        help="Euronews languages to process (default: all six languages).")
    args = parser.parse_args()

    speech_top_seg_repo = args.speech_top_seg_repo
    if not os.path.isdir(speech_top_seg_repo):
        parser.error("Path to SpeechTopSeg Github repo does not exist.")

    data_dir = os.path.join(speech_top_seg_repo, "additional_experiments", "data")
    if not os.path.isdir(data_dir):
        parser.error("Data dir within SpeechTopSeg repo does not exist. "
                     "Check if repo structure has changed and adapt script if needed.")

    cookies_fp = args.cookies
    if cookies_fp is not None and not os.path.isfile(cookies_fp):
        parser.error("Cookies file provided does not exist.")

    for language in args.languages:
        json_dir = os.path.join(data_dir, f"euronews_{language}", "json")
        if not os.path.isdir(json_dir):
            parser.error(f"JSON directory does not exist: {json_dir}")

    for language in args.languages:
        subset = f"euronews_{language}"
        json_dir = os.path.join(data_dir, subset, "json")
        video_ids = [x[-16:-5] for x in glob.glob(f"{json_dir}/*.json")]

        topics_dir = os.path.join(data_dir, subset, "topics")
        os.makedirs(topics_dir, exist_ok=True)

        log_path = os.path.join(data_dir, subset, "topics_download.log")
        ids_already_downloaded = set()
        for p in glob.glob(f"{topics_dir}/*.json"):
            try:
                with open(p, encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and valid_chapters(data.get("chapters")):
                    ids_already_downloaded.add(os.path.basename(p)[:-5])
                    continue
            except (OSError, ValueError):
                pass
            log_line(log_path, f"{os.path.basename(p)}\tRETRY\tInvalid or missing chapter data")
        video_ids = [vid for vid in video_ids if vid not in ids_already_downloaded]
        print(f"[{subset}] {len(ids_already_downloaded)} topic files already exist, downloading {len(video_ids)}.", flush=True)

        ydl_opts = {
            "cookiefile": cookies_fp or None,
            "skip_download": True,
            "extract_flat": False,
            "quiet": True,
            "noprogress": True,
            "no_warnings": True,
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ok = 0
            failed = 0
            print(f"Start downloading {len(video_ids)} video topics...")
            for video_id in tqdm(video_ids):
                out_path = os.path.join(topics_dir, f"{video_id}.json")
                tmp_path = None

                url = f"https://www.youtube.com/watch?v={video_id}"

                try:
                    info = ydl.extract_info(url, download=False)
                    if not info:
                        failed += 1
                        log_line(log_path, f"{video_id}\tFAILED\tNo info returned")
                        continue

                    data = extract_topic_json(info)
                    if not data["chapters"]:
                        failed += 1
                        log_line(log_path, f"{video_id}\tNO_CHAPTERS\tNo chapter data returned")
                        continue
                    if not valid_chapters(data["chapters"]):
                        failed += 1
                        log_line(log_path, f"{video_id}\tINVALID_CHAPTERS\tMissing title or invalid timestamps")
                        continue

                    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=topics_dir,
                                                     suffix=".tmp", delete=False) as f:
                        tmp_path = f.name
                        json.dump(data, f, ensure_ascii=False, indent=2)
                    os.replace(tmp_path, out_path)
                    tmp_path = None

                    ok += 1

                except DownloadError as e:
                    # Often deleted/private/region-blocked/etc.
                    failed += 1
                    log_line(log_path, f"{video_id}\tUNAVAILABLE\t{e}")
                    continue
                except Exception as e:
                    failed += 1
                    log_line(log_path, f"{video_id}\tERROR\t{repr(e)}")
                    continue
                finally:
                    if tmp_path is not None and os.path.exists(tmp_path):
                        os.remove(tmp_path)

        print(f"[{subset}] Done. ok={ok}, failed={failed}. Log: {log_path}", flush=True)


if __name__ == "__main__":
    main()
