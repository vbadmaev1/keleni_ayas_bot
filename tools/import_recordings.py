"""Подготовить речевые записи и черновики для Keleni Ayas."""

import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import numpy as np
import onnxruntime as ort

from bot.asr import Recognizer, SR, split
from bot.corpus import ROOT

FRAME = 15_600
HOP = 7_680
MODEL_SHA256 = "98936f40391a8817375cc430d83060b2f63063410d1d8b6ca39658234a2a2bef"
KALMYK = {"kalmyk", "xal", "калмыцкий", "калмыцкий язык"}
NON_NARRATIVE = re.compile(
    r"namdzhil boldyrev.*jangar|(?:,\s*|^)(?:traditional songs|poems|mantras)\s*$|"
    r"^1771 band$|^melodies\b|\btopshur performance\b", re.I)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    candidate = path.with_suffix(".tmp")
    candidate.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    candidate.replace(path)


def input_audio(path: Path) -> np.ndarray:
    raw = subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
         "-i", path, "-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"])
    return np.frombuffer(raw, dtype="<f4")


def encode_ogg(target: Path, waveform: np.ndarray | None = None, source: Path | None = None) -> None:
    input_args = (["-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0"]
                  if source is None else ["-protocol_whitelist", "file,pipe", "-i", source])
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-y", *input_args, "-map", "0:a:0",
                    "-ac", "1", "-c:a", "libopus", "-b:a", "32k", target],
                   input=waveform.tobytes() if waveform is not None else None, check=True)


class SpeechFilter:
    def __init__(self, models: Path):
        model = models / "yamnet.onnx"
        if hashlib.sha256(model.read_bytes()).hexdigest() != MODEL_SHA256:
            raise ValueError(f"Контрольная сумма YAMNet не совпала: {model}")
        with (models / "yamnet_class_map.csv").open(newline="", encoding="utf-8") as labels:
            classes = {row["display_name"]: int(row["index"]) for row in csv.DictReader(labels)}
        self.speech = [classes[name] for name in ("Speech", "Conversation", "Narration, monologue")]
        self.singing = [classes[name] for name in ("Singing", "Choir", "Chant", "Mantra",
                                                    "Child singing", "Humming")]
        self.music = classes["Music"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])

    def windows(self, waveform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(waveform) < FRAME:
            return np.zeros(0, bool), np.zeros(0, bool)
        windows = np.lib.stride_tricks.sliding_window_view(waveform, FRAME)[::HOP]
        scores = np.concatenate([
            self.session.run(None, {"waveform": np.ascontiguousarray(windows[i:i + 128])})[0]
            for i in range(0, len(windows), 128)
        ])
        speech = scores[:, self.speech].max(axis=1)
        singing = scores[:, self.singing].max(axis=1)
        music = scores[:, self.music]
        music_only = ((singing >= .25) & (singing >= .7 * speech)) | ((music >= .45) & (music >= 1.25 * speech))
        return (speech >= .32) & ~music_only, music_only


def speech_spans(waveform: np.ndarray, speech: np.ndarray, music: np.ndarray) -> list[tuple[int, int]]:
    spans = []
    for frame in np.flatnonzero(speech):
        start = frame * HOP + (FRAME - HOP) // 2
        end = min(len(waveform), start + HOP)
        if spans and start - spans[-1][1] <= 2 * HOP and not music[last_frame + 1:frame].any():
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
        last_frame = frame
    return [(max(0, a - int(.20 * SR)), min(len(waveform), b + int(.20 * SR)))
            for a, b in spans if b - a >= 2.8 * SR]


def speech_clips(waveform: np.ndarray, spans: list[tuple[int, int]], recognizer: Recognizer):
    for start, end in spans:
        for local_start, local_end in split(waveform[start:end], minlen=7, maxlen=17, pause=.45):
            a, b = start + round(local_start * SR), start + round(local_end * SR)
            if b - a < 3 * SR:
                continue
            clip = waveform[a:b]
            draft = " ".join(recognizer.recognize_waveform(clip))
            words = re.findall(r"[^\W\d_]+", draft.casefold())
            if len(words) >= 3 and len(set(words)) >= 2 and sum(map(len, words)) >= 8:
                yield a, b, clip, draft


def join_intervals(intervals, *, target: float, maximum: float, gap: float):
    group = []
    length = 0.0
    for interval in intervals:
        start, end = interval[:2]
        if group and (length + end - start > maximum or start - group[-1][1] > gap):
            yield group
            group, length = [], 0.0
        group.append(interval)
        length += end - start
        if length >= target:
            yield group
            group, length = [], 0.0
    if group:
        yield group


def annotation_clips(waveform: np.ndarray, spans, recognizer: Recognizer):
    clips = speech_clips(waveform, spans, recognizer)
    for group in join_intervals(clips, target=SR * 17, maximum=SR * 27.8, gap=SR * .9):
        yield (group[0][0], group[-1][1], np.concatenate([piece[2] for piece in group]),
               " ".join(piece[3] for piece in group))


def make_record(entry: dict, identifier: str, region: str, source: Path, classifier: SpeechFilter,
                recognizer: Recognizer, out: Path) -> dict | None:
    waveform = input_audio(source)
    speech, music = classifier.windows(waveform)
    spoken = float(speech.sum() * HOP / SR)
    spans = speech_spans(waveform, speech, music)
    if spoken < 8 or not spans:
        return None
    if region == "xinjiang" and (spoken < .52 * len(waveform) / SR or music.mean() > .28):
        return None

    sentences = []
    with TemporaryDirectory(dir=out) as folder:
        staging = Path(folder)
        full = staging / f"{identifier}.ogg"
        if region == "xinjiang":
            encode_ogg(full, source=source)
            duration = len(waveform) / SR
        else:
            clips = []
            cursor = 0
            for source_start, source_end, clip, draft in annotation_clips(waveform, spans, recognizer):
                n = len(sentences) + 1
                encode_ogg(staging / f"{n:03d}.ogg", clip)
                sentences.append({"n": n, "start": round(cursor / SR, 4),
                                  "end": round((cursor + len(clip)) / SR, 4),
                                  "source_start": round(source_start / SR, 4),
                                  "source_end": round(source_end / SR, 4),
                                  "lat": "", "cyr": draft, "ru": "", "en": "",
                                  "transcript_kind": "automatic"})
                cursor += len(clip)
                clips.append(clip)
            if not sentences:
                return None
            encode_ogg(full, np.concatenate(clips))
            duration = cursor / SR
            clips_dir = out / "audio" / "sent" / identifier
            clips_dir.mkdir(parents=True, exist_ok=True)
            for s in sentences:
                name = f"{s['n']:03d}.ogg"
                (staging / name).replace(clips_dir / name)
        full_dir = out / "audio" / "full"
        full_dir.mkdir(parents=True, exist_ok=True)
        full.replace(full_dir / full.name)
    description = entry.get("description", [])
    return {
        "id": identifier, "genre": f"recordings_{region}",
        "genre_ru": {"kalmyk": "Калмыцкие записи", "xinjiang": "Синьцзянские записи"}[region],
        "title_ru": entry["title"], "title_en": "", "dialect": "", "year": "", "place": "",
        "description": description if isinstance(description, str) else "\n\n".join(description),
        "source_url": entry.get("repository_url", ""), "source_license": entry.get("license", []),
        "source_license_url": entry.get("license_url", []),
        "source_filename": entry.get("original_filename", source.name),
        "speakers": [], "audio": True, "aligned": bool(sentences), "duration": round(duration, 3),
        "partial": False, "sentences": sentences,
    }


def region_for(entry: dict, labels: dict, regional_ids: set) -> str | None:
    if entry.get("region") in {"kalmyk", "xinjiang"}:
        return entry["region"]
    item_id = urlsplit(entry.get("repository_url", "")).path.rstrip("/").rsplit("/", 1)[-1]
    if item_id in regional_ids:
        return "xinjiang"
    languages = entry.get("languages") or labels.get(item_id, [])
    if languages and all(label.casefold().strip() in KALMYK for label in languages):
        return "kalmyk"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--xinjiang", type=Path)
    parser.add_argument("--classifier", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--asr-data", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    lock = args.output / "data" / "import-recordings.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return import_archive(args)


def import_archive(args):
    catalog = read_json(args.catalog)["records"] if args.catalog else []
    regional = read_json(args.xinjiang)["records"] if args.xinjiang else []
    regional_ids = {row["id"] for row in regional if row["source"] in {"xinjiang", "extension"}}
    labels = {row["id"]: row["languages"] for row in catalog}
    classifier = SpeechFilter(args.classifier)
    recognizer = Recognizer(args.asr_data)
    manifest = args.output / "corpus" / "recordings.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    records = read_json(manifest) if manifest.is_file() else []
    seen = {record["id"] for record in records}
    inputs = sorted(args.archive.glob("*/metadata.json"))
    failed = False
    for number, path in enumerate(inputs, 1):
        entry = read_json(path)
        basename = (entry.get("audio") or {}).get("file", "audio.m4a")
        source = path.parent / basename
        title = entry["title"]
        region = region_for(entry, labels, regional_ids)
        print(f"[{number}/{len(inputs)}] {title}", flush=True)
        if not source.is_file() or source.parent != path.parent:
            print("  Пропуск: аудио отсутствует", flush=True)
            continue
        if not region:
            print("  Пропуск: язык или место записи не подходят", flush=True)
            continue
        if NON_NARRATIVE.search(title):
            print("  Пропуск: песня, стихи или музыкальная запись", flush=True)
            continue
        signature = entry.get("source_url") or entry.get("repository_url")
        if signature:
            source_id = hashlib.sha256(signature.encode()).hexdigest()
        else:
            with source.open("rb") as audio_file:
                source_id = hashlib.file_digest(audio_file, "sha256").hexdigest()
        identifier = "recording_" + source_id[:20]
        if identifier in seen:
            print("  Уже в корпусе", flush=True)
            continue
        try:
            record = make_record(entry, identifier, region, source, classifier, recognizer, args.output)
        except subprocess.CalledProcessError as error:
            print(f"  Ошибка аудио: {error}", flush=True)
            failed = True
            continue
        if record is None:
            print("  Пропуск: недостаточно подходящей речи", flush=True)
            continue
        records.append(record)
        seen.add(identifier)
        write_json(manifest, records)
        print(f"  {record['genre_ru']} · {record['duration']:.0f} с · {len(record['sentences'])} фрагментов",
              flush=True)
        if record["description"]:
            print("  " + record["description"].replace("\n", " "), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
