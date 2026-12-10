"""Cut dead air, normalize loudness and write subtitles for raw videos."""

from __future__ import annotations

import argparse
import http.client
import importlib.util
import json
import logging
import math
import os
import re
import shutil
import signal
import ssl
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import uuid
from array import array
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from pathlib import Path

__version__ = "0.1.0"

# Working audio format: 48 kHz, stereo, 32-bit float little endian.
RATE = 48_000
CHANNELS = 2
SAMPLE_BYTES = 4 * CHANNELS
PCM = ["-f", "f32le", "-ar", str(RATE), "-ac", str(CHANNELS)]

# ffmpeg starts the clock of .ts and .mpg files at the first stream in use. This second output
# makes every pass over the source use both streams, so picture and sound share one clock.
SAME_CLOCK = ["-map", "0:V:0", "-map", "0:a:0", "-c", "copy", "-f", "null", os.devnull]

WINDOW = 0.02  # seconds per loudness reading
MIN_SOUND = 0.1  # isolated sounds shorter than this are clicks, not speech
FADE = RATE // 200  # 5 ms fade on both sides of a cut, so joins do not click

PEAK_LIMIT = -1.5  # dBTP, leaves headroom for the AAC encoder
MAX_GAIN = 30.0  # dB, so a recording of pure hiss is not blown up to full volume

API_URL = "https://api.groq.com/openai/v1"
API_KEY_VARIABLE = "VIDEOPREP_API_KEY"
API_MAX_BYTES = 25_000_000
DEFAULT_MODEL = {"local": "small", "api": "whisper-large-v3-turbo"}

LINE_CHARS = 42
CUE_CHARS = 2 * LINE_CHARS - 4
CUE_SECONDS = 6.0
CUE_MIN_SECONDS = 1.0
CUE_GAP = 0.8  # a pause this long always starts a new subtitle


class VideoprepError(Exception):
    """A problem the user can act on; shown without a traceback."""


@dataclass
class Media:
    codec: str
    fps: Fraction
    duration: float | None
    hdr: bool


@dataclass
class Word:
    start: float
    end: float
    text: str  # keeps its leading space, so words join with ""


# --- ffmpeg -----------------------------------------------------------------


def ffmpeg(*args: object, progress: bool = False) -> subprocess.CompletedProcess:
    """Run ffmpeg. With progress=True its live status line goes to the terminal."""
    command = ["ffmpeg", "-hide_banner", "-nostdin", "-y"]
    if progress:
        command += ["-loglevel", "error"]
        command += ["-stats"] if sys.stderr.isatty() else ["-nostats"]
    # Absolute paths: ffmpeg takes a relative "-a.mp4" for an option and "a:b.mp4" for a URL.
    command += [arg.absolute() if isinstance(arg, Path) else str(arg) for arg in args]
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=None if progress else subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode:
        details = "\n".join((result.stderr or "").strip().splitlines()[-5:])
        raise VideoprepError(f"ffmpeg failed (exit code {result.returncode})\n{details}".strip())
    return result


def is_old_ffmpeg() -> bool:
    """Before ffmpeg 7 two options had other names, which newer versions no longer accept."""
    banner = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout
    version = re.match(r"ffmpeg version n?(\d+)\.", banner)
    return version is not None and int(version[1]) < 7


def probe(path: Path) -> Media:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path.absolute()],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode:
        raise VideoprepError(f"cannot read the file: {result.stderr.strip()}")
    info = json.loads(result.stdout)
    streams = info.get("streams", [])
    video = next(
        (
            s
            for s in streams
            if s["codec_type"] == "video" and not s["disposition"].get("attached_pic")
        ),
        None,
    )
    if video is None:
        raise VideoprepError("no video stream found")
    if not any(s["codec_type"] == "audio" for s in streams):
        raise VideoprepError("no audio stream found, there is nothing to process")
    duration = video.get("duration") or info["format"].get("duration")
    return Media(
        codec=video.get("codec_name", "unknown"),
        fps=frame_rate(video),
        duration=float(duration) if duration else None,
        hdr=video.get("color_transfer") in ("smpte2084", "arib-std-b67"),
    )


def frame_rate(stream: dict) -> Fraction:
    """Pick a constant frame rate; phones and screen recorders often vary it.

    A value below 23 is usually a wrong guess after a slow start. A truly slow video gets
    30, which only repeats pictures and lets the cuts land closer to the speech.
    """
    for key in ("r_frame_rate", "avg_frame_rate"):
        numerator, _, denominator = stream.get(key, "0/0").partition("/")
        if int(denominator or 1) and 23 <= Fraction(int(numerator), int(denominator or 1)) <= 240:
            return Fraction(int(numerator), int(denominator or 1))
    return Fraction(30)


# --- dead air ---------------------------------------------------------------


def extract_audio(source: Path, target: Path) -> None:
    """Decode to PCM whose first sample sits at time 0, with timestamp gaps filled."""
    # rematrix_maxval keeps surround sound below full scale when it is mixed down to stereo.
    sync = f"aresample={RATE}:async=1:first_pts=0:rematrix_maxval=1"
    ffmpeg("-i", source, "-map", "0:a:0", "-af", sync, *PCM, target, *SAME_CLOCK)


def pcm_seconds(pcm: Path) -> float:
    return pcm.stat().st_size / SAMPLE_BYTES / RATE


def loudness_envelope(pcm: Path) -> list[float]:
    """RMS level in dB of every 20 ms window."""
    key = "lavfi.astats.Overall.RMS_level"
    chain = (
        f"highpass=f=100,asetnsamples=n={int(RATE * WINDOW)},"
        f"astats=metadata=1:reset=1,ametadata=mode=print:key={key}:file=-"
    )
    output = ffmpeg(*PCM, "-i", pcm, "-af", chain, "-f", "null", os.devnull).stdout
    levels = []
    for line in output.splitlines():
        if line.startswith(key):
            level = float(line.partition("=")[2])
            levels.append(level if level > -120 else -120.0)  # also catches -inf and nan
    return levels


def mean_level(levels: list[float]) -> float:
    return 10 * math.log10(sum(10 ** (level / 10) for level in levels) / len(levels))


def pick_threshold(levels: list[float]) -> float | None:
    """Find a level between the room noise and the voice, or None if they overlap.

    The voice level is a gated mean (as in EBU R128), so long pauses do not drag it
    down. The threshold stays well below the voice to protect quiet words.
    """
    audible = [level for level in levels if level > -70]
    if not audible:
        return None
    floor = sorted(levels)[len(levels) // 10]
    gate = max(mean_level(audible) - 10, floor + 6)  # stays above the noise in long pauses
    voice = mean_level([level for level in audible if level > gate] or [gate])
    noise = max(floor, voice - 50)
    threshold = min(noise + 0.4 * (voice - noise), voice - 16)
    return threshold if threshold >= noise + 3 else None


def find_sound(
    levels: list[float], threshold: float, min_silence: float
) -> list[tuple[float, float]]:
    """Return (start, end) times of sound, split at pauses of min_silence or longer."""
    max_gap = min_silence / WINDOW
    runs: list[list[int]] = []
    for index, level in enumerate(levels):
        if level < threshold:
            continue
        if runs and index - runs[-1][1] < max_gap:
            runs[-1][1] = index + 1
        else:
            runs.append([index, index + 1])
    return [
        (start * WINDOW, end * WINDOW) for start, end in runs if (end - start) * WINDOW >= MIN_SOUND
    ]


def to_frames(
    sounds: list[tuple[float, float]], padding: float, duration: float, fps: Fraction
) -> list[tuple[int, int]]:
    """Pad the sounds and snap them to whole video frames, so both streams stay in sync.

    Words start sharply but fade out, so three quarters of the pause go after the sound.
    """
    total = max(1, round(duration * fps))
    ranges: list[tuple[int, int]] = []
    for start, end in sounds:
        first = max(0, math.floor((start - 0.5 * padding) * fps))
        last = min(total, math.ceil((end + 1.5 * padding) * fps))
        if ranges and first <= ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], max(last, ranges[-1][1]))
        elif first < last:
            ranges.append((first, last))
    return ranges


def cut_audio(source: Path, target: Path, ranges: list[tuple[int, int]], fps: Fraction) -> None:
    """Copy the kept frame ranges sample by sample, with a short fade at every join."""

    def sample(frame: int) -> int:
        return round(frame * RATE / fps)

    def read(stream, samples: int) -> bytes:
        size = samples * SAMPLE_BYTES
        return stream.read(size).ljust(size, b"\0")  # audio may end before the video

    def fade(data: bytes, rising: bool) -> bytes:
        values = array("f", data)
        steps = len(values) // CHANNELS
        for i in range(len(values)):
            step = i // CHANNELS
            values[i] *= (step if rising else steps - 1 - step) / steps
        return values.tobytes()

    written = 0
    with source.open("rb") as src, target.open("wb") as dst:
        for first, last in ranges:
            # Lengths come from the output position, so rounding never adds up to drift.
            length = sample(written + last - first) - sample(written)
            written += last - first
            edge = min(FADE, length // 2)
            src.seek(sample(first) * SAMPLE_BYTES)
            dst.write(fade(read(src, edge), rising=True))
            body = length - 2 * edge
            while body:
                block = min(body, RATE)
                dst.write(read(src, block))
                body -= block
            dst.write(fade(read(src, edge), rising=False))


def select_expression(ranges: list[tuple[int, int]]) -> str:
    """Frame filter as a balanced tree, so thousands of cuts stay cheap to evaluate."""
    if len(ranges) == 1:
        first, last = ranges[0]
        return f"between(n,{first},{last - 1})"
    middle = len(ranges) // 2
    left, right = select_expression(ranges[:middle]), select_expression(ranges[middle:])
    return f"if(lt(n,{ranges[middle][0]}),{left},{right})"


# --- loudness ---------------------------------------------------------------


def gain_filter(gain: float, limit: bool) -> str:
    chain = f"volume={gain:.2f}dB"
    if limit:  # oversampled, so peaks between samples are caught too
        ceiling = 10 ** (PEAK_LIMIT / 20)
        chain += f",aresample=192000,alimiter=limit={ceiling:.4f}:level=false,aresample={RATE}"
    return chain


def measure_loudness(pcm: Path, chain: str = "anull") -> tuple[float, float]:
    """Return integrated loudness (LUFS) and true peak (dBTP)."""
    meter = f"{chain},ebur128=peak=true:framelog=verbose"
    log = ffmpeg(*PCM, "-i", pcm, "-af", meter, "-f", "null", os.devnull).stderr
    loudness, peak = re.findall(r"(?:I|Peak): +(\S+)", log[log.rindex("Summary:") :])
    return float(loudness), float(peak)


def normalize(pcm: Path, target: float) -> tuple[str, str]:
    """Return the filter that reaches the target loudness and a line for the report."""
    loudness, peak = measure_loudness(pcm)
    if loudness <= -70:  # what the meter reports for silence
        return "anull", "audio is silent, loudness left unchanged"
    gain = min(target - loudness, MAX_GAIN)
    limit = peak + gain > PEAK_LIMIT
    chain = gain_filter(gain, limit)
    result = loudness + gain
    if limit:  # the limiter takes a little loudness away; measure it and give it back
        result, _ = measure_loudness(pcm, chain)
        correction = min(target - result, 6.0, MAX_GAIN - gain)
        chain = gain_filter(gain + correction, limit)
        result, _ = measure_loudness(pcm, chain)
    return chain, f"{loudness:.1f} -> {result:.1f} LUFS"


# --- transcription ----------------------------------------------------------


@cache
def load_whisper(model: str):
    import ctranslate2
    from faster_whisper import WhisperModel

    ctranslate2.set_log_level(logging.ERROR)
    try:
        return WhisperModel(model, compute_type="auto")
    except Exception as error:  # unknown model, failed download, ...
        raise VideoprepError(f"cannot load the speech model: {error}") from error


def transcribe_local(video: Path, workdir: Path, model: str, language: str | None) -> list[Word]:
    import numpy

    # Decoding here instead of in faster-whisper avoids its PyAV version conflicts.
    audio = workdir / "speech.f32"
    ffmpeg("-i", video, "-map", "0:a:0", "-ac", 1, "-ar", 16_000, "-f", "f32le", audio)
    try:
        segments, _ = load_whisper(model).transcribe(
            numpy.fromfile(audio, dtype="<f4"),
            language=language,
            word_timestamps=True,
            vad_filter=True,
            condition_on_previous_text=False,  # stops one mistake from repeating forever
        )
        return [Word(w.start, w.end, w.word) for segment in segments for w in segment.words or []]
    except Exception as error:  # out of memory, missing GPU library, ...
        raise VideoprepError(f"transcription failed: {error}") from error


def transcribe_api(
    video: Path, workdir: Path, model: str, language: str | None, url: str
) -> list[Word]:
    """Use any endpoint that speaks the OpenAI transcription format with timestamps."""
    import truststore

    audio = workdir / "speech.m4a"
    only_sound = ["-vn", "-map_metadata", -1, "-map_chapters", -1]  # no title, no GPS position
    ffmpeg("-i", video, *only_sound, "-ac", 1, "-ar", 16_000, "-c:a", "aac", "-b:a", "32k", audio)
    if audio.stat().st_size > API_MAX_BYTES:
        raise VideoprepError("too long for the API (25 MB of audio), use --transcribe local")

    fields = {"model": model, "response_format": "verbose_json"}
    if language:
        fields["language"] = language
    boundary = uuid.uuid4().hex
    body = b"".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        for name, value in fields.items()
    )
    body += (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="speech.m4a"\r\n'
        "Content-Type: audio/mp4\r\n\r\n"
    ).encode()
    body += audio.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        f"{url.rstrip('/')}/audio/transcriptions",
        data=body,
        headers={
            "Authorization": f"Bearer {os.environ[API_KEY_VARIABLE].strip()}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": f"videoprep/{__version__}",
        },
    )
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    try:
        with urllib.request.urlopen(request, timeout=600, context=context) as response:
            answer = json.load(response)
    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", "replace")[:500]
        raise VideoprepError(f"the API answered {error.code}: {details}") from None
    except (OSError, ValueError, http.client.HTTPException) as error:
        raise VideoprepError(f"the API request failed: {error}") from None

    if answer.get("text", "").strip() and not answer.get("segments"):
        raise VideoprepError(f"model {model!r} returned no timestamps, pick a Whisper model")
    return [word for segment in answer.get("segments") or [] for word in spread_words(segment)]


def spread_words(segment: dict) -> list[Word]:
    """Estimate word times inside a segment from the length of each word."""
    text = " " + " ".join(segment["text"].split())
    # Chinese and Japanese are written without spaces, so there every character is a word.
    texts = re.findall(r" ?(?:[\u3040-\u9fff][^\w\s]*|[^\s\u3040-\u9fff]+)", text)
    if not texts:
        return []
    scale = (segment["end"] - segment["start"]) / sum(map(len, texts))
    words, position = [], segment["start"]
    for text in texts:
        end = position + len(text) * scale
        words.append(Word(position, end, text))
        position = end
    return words


# --- subtitles --------------------------------------------------------------


def cue_text(words: list[Word]) -> str:
    return "".join(word.text for word in words).strip()


def build_cues(words: list[Word], duration: float = math.inf) -> list[tuple[float, float, str]]:
    """Group words into subtitles that break at sentences and pauses."""
    groups: list[list[Word]] = []
    for word in words:
        if not word.text.strip():
            continue
        if groups:
            group = groups[-1]
            last = group[-1].text.strip()
            sentence_end = (
                last.rstrip("\"'”’»)").endswith(tuple(".?!…。？！"))
                and not word.text.strip()[0].islower()  # "39. ilçe", "etc. and"
                and not re.fullmatch(r"(\d\d?|Dr|Doç|Mr|Mrs|Ms|Prof|St)\.", last)  # "3. Oktober"
            )
            long_enough = group[-1].end - group[0].start >= CUE_MIN_SECONDS
            if word.start - group[-1].end < CUE_GAP and not (sentence_end and long_enough):
                group.append(word)
                continue
        groups.append([word])

    parts = [part for group in groups for part in split_group(group)]
    cues = []
    for index, part in enumerate(parts):
        limit = parts[index + 1][0].start if index + 1 < len(parts) else max(duration, part[-1].end)
        end = min(max(part[-1].end, part[0].start + CUE_MIN_SECONDS), limit)
        if end > part[0].start:
            cues.append((part[0].start, end, two_lines(cue_text(part))))
    return cues


def split_group(words: list[Word]) -> list[list[Word]]:
    """Halve a group until it fits on screen, preferably after a comma."""
    fits = len(cue_text(words)) <= CUE_CHARS and words[-1].end - words[0].start <= CUE_SECONDS
    if fits or len(words) == 1:
        return [words]
    total = len(cue_text(words))

    def cost(index: int) -> float:
        distance = abs(len(cue_text(words[:index])) / total - 0.5)
        if words[index - 1].text.endswith(tuple(",;:、，")):
            distance -= 0.2
        if not words[index].text.startswith(" "):  # inside a word, as in "6-year|-old"
            distance += 0.3
        return distance

    middle = min(range(1, len(words)), key=cost)
    return split_group(words[:middle]) + split_group(words[middle:])


def two_lines(text: str) -> str:
    spaces = [match.start() for match in re.finditer(" ", text)]
    if len(text) <= LINE_CHARS or not spaces:
        return text
    middle = min(spaces, key=lambda position: abs(position - len(text) / 2))
    return f"{text[:middle]}\n{text[middle + 1 :]}"


def timestamp(seconds: float) -> str:
    milliseconds = round(seconds * 1000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{milliseconds // 1000:02},{milliseconds % 1000:03}"


def to_srt(cues: list[tuple[float, float, str]]) -> str:
    return "\n".join(
        f"{number}\n{timestamp(start)} --> {timestamp(end)}\n{text}\n"
        for number, (start, end, text) in enumerate(cues, 1)
    )


# --- pipeline ---------------------------------------------------------------


def clock(seconds: float) -> str:
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes}:{seconds:02}"


def plan_cuts(pcm: Path, media: Media, args: argparse.Namespace) -> list[tuple[int, int]] | None:
    """Return the frame ranges to keep, or None to keep the whole video."""
    levels = loudness_envelope(pcm)
    duration = max(media.duration or 0, len(levels) * WINDOW)  # the sound may be longer
    threshold = pick_threshold(levels) if args.threshold is None else args.threshold
    if threshold is None:
        print("  cuts      none: voice and background are too close, try --threshold")
        return None
    sounds = find_sound(levels, threshold, args.min_silence)
    if not sounds:
        print(f"  cuts      none: nothing is louder than {threshold:.0f} dB")
        return None
    ranges = to_frames(sounds, args.padding, duration, media.fps)
    kept = float(sum(last - first for first, last in ranges) / media.fps)
    if kept >= duration - 0.1:
        print(f"  cuts      none: no pause below {threshold:.0f} dB is long enough")
        return None
    print(
        f"  cuts      {clock(duration)} -> {clock(kept)}, "
        f"{len(ranges)} part{'s' * (len(ranges) > 1)} kept, "
        f"{100 * (1 - kept / duration):.0f}% removed (below {threshold:.0f} dB)"
    )
    return ranges


def render(
    source: Path,
    pcm: Path,
    target: Path,
    media: Media,
    ranges: list[tuple[int, int]] | None,
    audio_filter: str,
    args: argparse.Namespace,
) -> None:
    if ranges is None and media.codec in ("h264", "hevc"):
        video = ["-c:v", "copy"]  # nothing was cut, so keep the original picture
        if media.codec == "hevc":
            video += ["-tag:v", "hvc1"]  # Apple players need this tag
    else:
        if media.hdr:
            print("  warning   HDR video is re-encoded as 8-bit, colors may look different")
        fps = media.fps
        filters = "crop=trunc(iw/2)*2:trunc(ih/2)*2"  # H.264 needs even dimensions
        if ranges is not None:
            filters = (
                f"fps={fps}:start_time=0,select='{select_expression(ranges)}',"
                f"setpts=N*{fps.denominator}/({fps.numerator}*TB),{filters}"
            )
        filters = f"bwdif=deint=interlaced:mode=send_frame,{filters}"  # skips progressive frames
        script = target.with_suffix(".filter")
        script.write_text(filters, encoding="utf-8")
        old = is_old_ffmpeg()
        video = ["-filter_script:v" if old else "-/filter:v", script, "-c:v", "libx264"]
        video += ["-pix_fmt", "yuv420p", "-crf", args.crf, "-preset", args.preset]
        if ranges is not None:
            video += ["-r", fps, "-map_chapters", -1]  # old chapter times no longer match
        else:  # keep the exact time of every frame
            video += ["-vsync" if old else "-fps_mode", "vfr", "-enc_time_base", "1/90000"]
    ffmpeg(
        *("-i", source, *PCM, "-i", pcm, "-map", "0:V:0", "-map", "1:a:0", *video),
        *("-af", audio_filter, "-ar", RATE, "-c:a", "aac", "-b:a", "192k"),
        *("-movflags", "+faststart", target, *SAME_CLOCK),
        progress=True,
    )


def process(source: Path, args: argparse.Namespace) -> None:
    print(source.name)
    if len(args.videos) > 1 and source.name.endswith(".clean.mp4"):  # matched by *.mp4
        print("  skipped, this is the result of an earlier run")
        return
    if not source.is_file():
        raise VideoprepError("file not found")
    folder = args.output_dir or source.parent
    output = folder / f"{source.stem}.clean.mp4"
    subtitles = output.with_suffix(".srt")
    if not (args.overwrite or args.dry_run):
        for path in (output, subtitles):
            if path.exists():
                raise VideoprepError(f"{path} already exists, use --overwrite to replace it")
    media = probe(source)

    # Work next to the output: there is room for it there, and the final move is atomic.
    if not args.dry_run:
        folder.mkdir(parents=True, exist_ok=True)
    place = None if args.dry_run else folder
    with tempfile.TemporaryDirectory(prefix=".videoprep-", dir=place) as temporary:
        workdir = Path(temporary)
        audio = workdir / "audio.pcm"
        extract_audio(source, audio)
        if media.duration and pcm_seconds(audio) < media.duration - 1:
            end = clock(pcm_seconds(audio))
            print(f"  warning   the sound ends at {end}, the file may be incomplete")

        ranges = None if args.no_cut else plan_cuts(audio, media, args)
        if args.dry_run:
            return
        if ranges is not None:
            full, audio = audio, workdir / "cut.pcm"
            cut_audio(full, audio, ranges, media.fps)
            full.unlink()

        audio_filter = "anull"
        if not args.no_normalize:
            audio_filter, report = normalize(audio, args.lufs)
            print(f"  loudness  {report}")

        draft = workdir / "video.mp4"
        render(source, audio, draft, media, ranges, audio_filter, args)
        # ffmpeg reports success even when the drive with the source is unplugged halfway.
        if not source.is_file() and (probe(draft).duration or 0) < pcm_seconds(audio) - 1:
            raise VideoprepError("the source disappeared, is its drive still connected?")
        audio.unlink()
        os.replace(draft, output)
        print(f"  video     {output}")

        if args.transcribe != "none":
            subtitles.unlink(missing_ok=True)  # an old one would not match if this fails
            model = args.model or DEFAULT_MODEL[args.transcribe]
            if args.transcribe == "local":
                words = transcribe_local(output, workdir, model, args.language)
            else:
                words = transcribe_api(output, workdir, model, args.language, args.api_url)
            cues = build_cues(words, probe(output).duration or math.inf)
            subtitles.write_text(to_srt(cues), encoding="utf-8")
            print(f"  subtitles {subtitles} ({len(cues)} entries)")


def expand(video: Path) -> list[Path]:
    """Look up *.mp4 here too, because the Windows shells pass it on as it is."""
    if "*" not in video.name or video.exists():
        return [video]
    return sorted(video.parent.glob(video.name)) or [video]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="videoprep", description=__doc__)
    add = parser.add_argument
    add("videos", nargs="+", type=Path, help="raw video files")
    add("-o", "--output-dir", type=Path, help="where to write results (default: next to the input)")
    add("--overwrite", action="store_true", help="replace existing results")
    add("--dry-run", action="store_true", help="only report what would be cut")
    add("--version", action="version", version=__version__)

    cut = parser.add_argument_group("dead air").add_argument
    cut("--no-cut", action="store_true", help="keep all pauses")
    silence_help = "shortest pause to cut, in seconds (default: %(default)s)"
    cut("--min-silence", type=float, default=0.6, metavar="S", help=silence_help)
    padding_help = "pause to keep around speech, in seconds (default: %(default)s)"
    cut("--padding", type=float, default=0.15, metavar="S", help=padding_help)
    cut(
        "--threshold", type=float, metavar="DB", help="silence level, e.g. -40 (default: automatic)"
    )

    sound = parser.add_argument_group("loudness").add_argument
    sound("--no-normalize", action="store_true", help="keep the original loudness")
    sound("--lufs", type=float, default=-14.0, help="target loudness (default: %(default)s)")

    text = parser.add_argument_group("subtitles").add_argument
    engine_help = "speech engine (default: %(default)s)"
    text("--transcribe", choices=["local", "api", "none"], default="local", help=engine_help)
    text("--language", metavar="CODE", help="spoken language, e.g. en or tr (default: detect)")
    model_help = "Whisper model (default: {local} locally, {api} with the API)"
    text("--model", metavar="NAME", help=model_help.format(**DEFAULT_MODEL))
    url_help = f"base URL, the key is read from {API_KEY_VARIABLE} (default: %(default)s)"
    text("--api-url", default=API_URL, metavar="URL", help=url_help)

    encode = parser.add_argument_group("video").add_argument
    quality_help = "H.264 quality, lower is better (default: %(default)s)"
    encode("--crf", type=int, default=18, metavar="N", help=quality_help)
    encode("--preset", default="medium", help="H.264 speed preset (default: %(default)s)")

    args = parser.parse_args(argv)
    if args.min_silence <= 0 or args.padding < 0:
        parser.error("--min-silence must be positive and --padding cannot be negative")
    if not -70 <= args.lufs <= -5:
        parser.error("--lufs must be between -70 and -5")
    if not args.api_url.startswith(("http://", "https://")):
        parser.error("--api-url must start with http:// or https://")
    args.videos = [path for video in args.videos for path in expand(video)]
    results = [(args.output_dir or video.parent) / video.stem for video in args.videos]
    for result in results:
        if results.count(result) > 1:
            parser.error(f"two inputs would both become {result}.clean.mp4")
    return args


def check_setup(args: argparse.Namespace) -> None:
    """Fail before the long work starts, not after it."""
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise VideoprepError(f"{tool} not found, install it from https://ffmpeg.org")
    if args.dry_run:
        return
    if args.transcribe == "local":
        if not importlib.util.find_spec("faster_whisper"):
            raise VideoprepError("faster-whisper is missing: pip install faster-whisper")
        print("loading the speech model (the first run downloads it)")
        model = args.model or DEFAULT_MODEL["local"]
        languages = load_whisper(model).supported_languages
        if args.language and args.language not in languages:
            raise VideoprepError(
                f"model {model!r} has no language {args.language!r}, use a code like en or tr"
            )
    if args.transcribe == "api" and not os.environ.get(API_KEY_VARIABLE):
        raise VideoprepError(f"set {API_KEY_VARIABLE} to use --transcribe api")


def stop(number: int, frame: object) -> None:
    """kill or a closed terminal: stop like Ctrl-C, so the temporary files go away."""
    signal.signal(number, signal.SIG_IGN)  # a closed terminal sends the signal twice
    raise KeyboardInterrupt


def main() -> int:
    args = parse_args()
    for number in {signal.SIGTERM, getattr(signal, "SIGHUP", signal.SIGTERM)}:  # Windows: no SIGHUP
        if signal.getsignal(number) == signal.SIG_DFL:  # keeps nohup working
            signal.signal(number, stop)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace", line_buffering=True)
    failed = 0
    try:
        check_setup(args)
        for video in args.videos:
            try:
                process(video, args)
            except (VideoprepError, OSError) as error:  # OSError: full disk, read-only folder, ...
                print(f"  error: {error}", file=sys.stderr)
                failed += 1
    except VideoprepError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nstopped", file=sys.stderr)
        return 130
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
