import json
import re
import signal
import subprocess
import sys
import threading
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

import videoprep as vp
from videoprep import Word

NTSC = Fraction(30000, 1001)


def ffmpeg(*args):
    command = ["ffmpeg", "-v", "error", "-y", *map(str, args)]
    return subprocess.run(command, check=True, capture_output=True).stdout


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["videoprep", *map(str, args)])
    return vp.main()


def stream_info(path, stream="v:0"):
    command = ["ffprobe", "-v", "error", "-select_streams", stream, "-show_streams", "-of", "json"]
    return json.loads(subprocess.check_output([*command, str(path)]))["streams"][0]


# --- finding dead air -------------------------------------------------------


def levels(*parts):
    """Build an envelope from (dB, seconds) pairs."""
    return [db for db, seconds in parts for _ in range(round(seconds / vp.WINDOW))]


def test_threshold_lies_between_noise_and_voice():
    threshold = vp.pick_threshold(levels((-60, 3), (-20, 3), (-60, 3)))
    assert -57 <= threshold <= -36


def test_threshold_ignores_how_much_of_the_video_is_silent():
    short = vp.pick_threshold(levels((-60, 2), (-20, 8)))
    long = vp.pick_threshold(levels((-60, 200), (-20, 8)))
    assert short == pytest.approx(long, abs=0.5)
    assert vp.pick_threshold(levels((-42, 200), (-20, 8))) is not None  # noisy room


@pytest.mark.parametrize("parts", [[(-120, 5)], [(-30, 5)], [(-32, 5), (-20, 5)]])
def test_no_threshold_without_a_clear_difference(parts):
    assert vp.pick_threshold(levels(*parts)) is None


def test_only_long_pauses_split_the_sound():
    envelope = levels((-60, 1), (-20, 1), (-60, 0.4), (-20, 1), (-60, 0.8), (-20, 1))
    sounds = vp.find_sound(envelope, -40, 0.6)
    assert sounds == [pytest.approx((1, 3.4)), pytest.approx((4.2, 5.2))]


def test_clicks_are_dropped():
    envelope = levels((-60, 2), (-10, 0.04), (-60, 2), (-20, 1))
    assert vp.find_sound(envelope, -40, 0.6) == [pytest.approx((4.04, 5.04))]


def test_ranges_are_clamped_and_merged():
    sounds = [(0.05, 1.0), (1.2, 2.0), (5.0, 9.95)]
    assert vp.to_frames(sounds, 0.15, 10.0, Fraction(10)) == [(0, 23), (49, 100)]


@pytest.mark.parametrize("count", [1, 2, 7, 3000])
def test_select_expression_keeps_exactly_the_ranges(count):
    ranges = [(10 * i + 3, 10 * i + 7) for i in range(count)]
    expression = vp.select_expression(ranges)
    python = re.sub(r"\bif\(", "choose(", expression)
    if count <= 7:
        names = {
            "choose": lambda condition, yes, no: yes if condition else no,
            "lt": lambda a, b: a < b,
            "between": lambda n, first, last: first <= n <= last,
        }
        kept = [n for n in range(10 * count + 10) if eval(python, {**names, "n": n})]
        assert kept == [n for first, last in ranges for n in range(first, last)]
    else:  # ffmpeg has to accept thousands of cuts
        depth = max(expression[:i].count("(") - expression[:i].count(")") for i in range(0, 5000))
        assert depth < 20


def test_frame_rate_falls_back_when_the_container_lies():
    assert vp.frame_rate({"r_frame_rate": "30000/1001"}) == NTSC
    assert vp.frame_rate({"r_frame_rate": "1000/1", "avg_frame_rate": "24/1"}) == 24
    assert vp.frame_rate({"r_frame_rate": "90000/1", "avg_frame_rate": "0/0"}) == 30
    assert vp.frame_rate({"r_frame_rate": "10/1", "avg_frame_rate": "42/1"}) == 42


# --- subtitles --------------------------------------------------------------


def words(text, start=0.0, step=0.3):
    return [
        Word(start + i * step, start + (i + 1) * step, f" {word}")
        for i, word in enumerate(text.split())
    ]


def test_cues_break_at_sentences_and_pauses():
    spoken = words("This is the first one. And the second") + words("after a pause", start=9)
    texts = [text for _, _, text in vp.build_cues(spoken)]
    assert texts == ["This is the first one.", "And the second", "after a pause"]


def test_long_sentences_fit_on_two_lines_without_overlap():
    cues = vp.build_cues(words("several ordinary words, " * 40))
    assert len(cues) > 5
    for (start, end, text), following in zip(cues, [*cues[1:], (1e9, 0, "")], strict=True):
        assert start < end <= following[0]
        assert end - start <= vp.CUE_SECONDS + 1e-6
        assert len(text.split("\n")) <= 2
        assert max(map(len, text.split("\n"))) <= vp.LINE_CHARS + 6


@pytest.mark.parametrize(
    "sentence",
    [
        "Bugün hep birlikte İstanbul'un 39. ilçesini gezdik.",
        "Yesterday I finally met Dr. Smith in London.",
        "Wir sehen uns wieder am 3. Oktober in Berlin.",
    ],
)
def test_a_period_inside_a_sentence_does_not_end_the_subtitle(sentence):
    texts = [text.replace("\n", " ") for _, _, text in vp.build_cues(words(sentence))]
    assert texts == [sentence]


def test_long_sentences_are_not_cut_inside_a_word():
    texts = [" an", " open", "-source", " tool"] * 20
    spoken = [Word(i * 0.3, (i + 1) * 0.3, text) for i, text in enumerate(texts)]
    assert not [text for _, _, text in vp.build_cues(spoken) if text.startswith("-")]


def test_the_last_subtitle_ends_with_the_video():
    assert vp.build_cues(words("Okay."), duration=0.5) == [(0, 0.5, "Okay.")]


def test_srt_format():
    assert vp.timestamp(3661.9996) == "01:01:02,000"
    srt = vp.to_srt([(0, 1.5, "Merhaba"), (2, 3, "dünya")])
    assert srt == (
        "1\n00:00:00,000 --> 00:00:01,500\nMerhaba\n\n2\n00:00:02,000 --> 00:00:03,000\ndünya\n"
    )


def test_spread_words_covers_the_segment():
    spread = vp.spread_words({"start": 2.0, "end": 5.0, "text": " a longer sentence "})
    assert (spread[0].start, spread[-1].end) == (2.0, pytest.approx(5.0))
    assert vp.cue_text(spread) == "a longer sentence"


def test_text_without_spaces_is_split_too():
    spread = vp.spread_words({"start": 0, "end": 24, "text": "大家好，欢迎回来。" * 8})
    assert max(end - start for start, end, _ in vp.build_cues(spread)) <= vp.CUE_SECONDS


# --- whole pipeline ---------------------------------------------------------

PERIOD = 1.7321  # does not line up with video frames or audio blocks
EVENT = f"lt(mod(t,{PERIOD}),0.4)"


def make_video(path, seconds, rate=NTSC, size="160x90", volume=0.05, options=()):
    """A white flash together with a beep, 0.4 s long, every PERIOD seconds."""
    picture = (
        f"color=black:s={size}:r={rate}:d={seconds},drawbox=t=fill:color=white:enable='{EVENT}'"
    )
    sound = f"aevalsrc='{volume}*{EVENT}*sin(2*PI*1000*t)':s=48000:d={seconds}"
    ffmpeg(
        *("-f", "lavfi", "-i", picture, "-f", "lavfi", "-i", sound),
        *("-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", *options, path),
    )
    return path


def event_offsets(path):
    """Return beep time minus flash time for every event."""
    rate = Fraction(stream_info(path)["r_frame_rate"])
    pixels = ffmpeg("-i", path, "-vf", "scale=1:1,format=gray", "-f", "rawvideo", "-")
    flashes = [
        float(i / rate)
        for i in range(len(pixels))
        if pixels[i] > 127 and (i == 0 or pixels[i - 1] < 128)
    ]
    sync = "aresample=48000:async=1:first_pts=0"
    raw = ffmpeg("-i", path, "-map", "0:a", "-af", sync, "-ac", 1, "-f", "s16le", "-")
    samples = memoryview(raw).cast("h")
    limit = max(samples) // 4
    beeps, last = [], -48000
    for i, value in enumerate(samples):
        if value > limit:
            if i - last > 4800:
                beeps.append(i / 48000)
            last = i
    assert len(flashes) == len(beeps)
    return [beep - flash for beep, flash in zip(beeps, flashes, strict=True)]


@pytest.mark.parametrize("rate", [NTSC, Fraction(25), Fraction(60)])
def test_audio_and_video_stay_in_sync_over_many_cuts(tmp_path, monkeypatch, rate):
    source = make_video(tmp_path / "raw.mp4", 87, rate)
    assert run(monkeypatch, source, "--transcribe", "none", "--preset", "ultrafast") == 0
    result = tmp_path / "raw.clean.mp4"
    before, after = event_offsets(source), event_offsets(result)
    assert len(after) == len(before) == 51
    assert max(abs(a - b) for a, b in zip(after, before, strict=True)) < 0.008
    video, audio = stream_info(result), stream_info(result, "a:0")
    part = 0.4 + 2 * 0.15 + vp.WINDOW + 1 / rate  # beep, padding and rounding outwards
    assert float(video["duration"]) == pytest.approx(51 * float(part), abs=1)
    one_frame = float(1 / rate) + 0.01
    assert float(video["duration"]) == pytest.approx(float(audio["duration"]), abs=one_frame)


def test_picture_and_sound_share_one_clock_in_transport_streams(tmp_path, monkeypatch):
    late_picture = ["-vf", "trim=start=0.6", "-af", "volume=0:enable='lt(t,1)'"]
    source = make_video(tmp_path / "raw.ts", 12, options=late_picture)
    assert run(monkeypatch, source, "--transcribe", "none") == 0
    assert max(map(abs, event_offsets(tmp_path / "raw.clean.mp4"))) < 0.05


def test_sound_after_the_last_picture_is_kept(tmp_path, monkeypatch):
    source = make_video(tmp_path / "raw.mp4", 12, options=["-vf", "trim=end=5"])
    assert run(monkeypatch, source, "--transcribe", "none") == 0
    audio = stream_info(tmp_path / "raw.clean.mp4", "a:0")
    assert float(audio["duration"]) == pytest.approx(7 * 0.73, abs=0.4)  # all 7 beeps


def test_no_picture_is_lost_after_a_slow_start(tmp_path, monkeypatch):
    slow = ["-vf", "select='gte(t,8)+not(mod(n,4))'", "-c:v", "mpeg4"]
    source = make_video(tmp_path / "raw.mov", 20, Fraction(60), options=slow)
    assert run(monkeypatch, source, "--transcribe", "none", "--no-cut") == 0
    result = stream_info(tmp_path / "raw.clean.mp4")
    assert result["nb_frames"] == stream_info(source)["nb_frames"]


def test_meter_reads_the_ebu_reference_tone(tmp_path):
    tone = f"{10 ** (-23 / 20)}*sin(2*PI*1000*t)"
    ffmpeg("-f", "lavfi", "-i", f"aevalsrc='{tone}|{tone}':s=48000:d=10", *vp.PCM, tmp_path / "pcm")
    assert vp.measure_loudness(tmp_path / "pcm") == pytest.approx((-23, -23), abs=0.1)


def test_loudness_reaches_the_target(tmp_path, monkeypatch):
    source = make_video(tmp_path / "raw.mp4", 20, volume=0.02)
    assert run(monkeypatch, source, "--transcribe", "none", "--lufs", "-16") == 0
    pcm = tmp_path / "check.pcm"
    vp.extract_audio(tmp_path / "raw.clean.mp4", pcm)
    loudness, peak = vp.measure_loudness(pcm)
    assert loudness == pytest.approx(-16, abs=0.3)
    assert peak < 0


def test_picture_is_copied_when_nothing_is_cut(tmp_path, monkeypatch):
    source = make_video(tmp_path / "raw.mp4", 5)
    assert run(monkeypatch, source, "--transcribe", "none", "--no-cut") == 0
    copy = ["-map", "0:v", "-c", "copy", "-f", "h264", "-"]
    assert ffmpeg("-i", source, *copy) == ffmpeg("-i", tmp_path / "raw.clean.mp4", *copy)


def test_odd_dimensions_and_unusual_names(tmp_path, monkeypatch):
    options = ["-pix_fmt", "yuv444p"]
    source = make_video(tmp_path / "ham görüntü 'son'.mkv", 8, size="161x91", options=options)
    assert run(monkeypatch, source, "-o", tmp_path / "out", "--transcribe", "none") == 0
    video = stream_info(tmp_path / "out" / "ham görüntü 'son'.clean.mp4")
    assert (video["width"], video["height"]) == (160, 90)


def test_dry_run_and_existing_results(tmp_path, monkeypatch, capsys):
    source = make_video(tmp_path / "raw.mp4", 8)
    assert run(monkeypatch, source, "--dry-run") == 0
    assert [path.name for path in tmp_path.iterdir()] == ["raw.mp4"]
    (tmp_path / "raw.clean.srt").write_text("my edits")
    assert run(monkeypatch, source, "--transcribe", "none") == 1
    assert "already exists" in capsys.readouterr().err
    assert (tmp_path / "raw.clean.srt").read_text() == "my edits"


def test_one_bad_file_does_not_stop_the_others(tmp_path, monkeypatch, capsys):
    broken = tmp_path / "broken.mp4"
    broken.write_text("not a video")
    blocked = make_video(tmp_path / "blocked.mp4", 5)
    (tmp_path / "blocked.clean.mp4").mkdir()  # a file cannot replace a folder
    source = make_video(tmp_path / "raw.mp4", 5)
    options = ["--transcribe", "none", "--overwrite"]
    assert run(monkeypatch, broken, blocked, source, *options) == 1
    assert (tmp_path / "raw.clean.mp4").is_file()
    errors = capsys.readouterr().err
    assert "cannot read the file" in errors and errors.count("error:") == 2


def test_names_that_look_like_options(tmp_path, monkeypatch):
    make_video(tmp_path / "-raw.mp4", 5)
    monkeypatch.chdir(tmp_path)
    assert run(monkeypatch, "--transcribe", "none", "--", "-raw.mp4") == 0


def test_inputs_with_the_same_result_name_are_refused(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        run(monkeypatch, "a.mov", "a.mp4")
    assert "a.clean.mp4" in capsys.readouterr().err


def test_a_wildcard_finds_the_videos_but_skips_earlier_results(tmp_path, monkeypatch, capsys):
    make_video(tmp_path / "raw.mp4", 5)
    make_video(tmp_path / "raw.clean.mp4", 5)
    assert run(monkeypatch, tmp_path / "*.mp4", "--dry-run") == 0  # as Windows shells pass it
    output = capsys.readouterr().out
    assert output.count("skipped") == 1 and output.count("parts kept") == 1
    assert run(monkeypatch, tmp_path / "*.mov", "--dry-run") == 1
    assert "file not found" in capsys.readouterr().err


def test_a_truncated_file_is_reported(tmp_path, monkeypatch, capsys):
    source = make_video(tmp_path / "raw.mp4", 20, options=["-movflags", "+faststart"])
    source.write_bytes(source.read_bytes()[: source.stat().st_size // 2])
    assert run(monkeypatch, source, "--dry-run") == 0
    assert "may be incomplete" in capsys.readouterr().out


def test_kill_leaves_no_temporary_files(tmp_path, monkeypatch):
    source = make_video(tmp_path / "raw.mp4", 5)
    monkeypatch.setattr(vp, "render", lambda *args: signal.raise_signal(signal.SIGTERM))
    try:
        assert run(monkeypatch, source, "--transcribe", "none") == 130
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
    assert [path.name for path in tmp_path.iterdir()] == ["raw.mp4"]


class FakeApi(BaseHTTPRequestHandler):
    status, answer, seen = 200, {}, {}

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        type(self).seen = {"path": self.path, "headers": dict(self.headers), "body": body}
        self.send_response(self.status)
        self.end_headers()
        self.wfile.write(json.dumps(self.answer).encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def api(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), FakeApi)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv(vp.API_KEY_VARIABLE, "secret")
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


def test_api_transcription(tmp_path, monkeypatch, api):
    FakeApi.status = 200
    FakeApi.answer = {
        "text": "Merhaba dünya.",
        "segments": [{"start": 0.0, "end": 1.5, "text": " Merhaba dünya."}],
    }
    monkeypatch.setenv(vp.API_KEY_VARIABLE, "secret\r\n")  # as read from a Windows text file
    source = make_video(tmp_path / "raw.mp4", 5, options=["-metadata", "title=private"])
    options = ["--transcribe", "api", "--api-url", api, "--language", "tr"]
    assert run(monkeypatch, source, *options) == 0
    srt = (tmp_path / "raw.clean.srt").read_text(encoding="utf-8")
    assert srt == "1\n00:00:00,000 --> 00:00:01,500\nMerhaba dünya.\n"
    assert FakeApi.seen["path"] == "/v1/audio/transcriptions"
    assert FakeApi.seen["headers"]["Authorization"] == "Bearer secret"
    assert b'name="language"\r\n\r\ntr\r\n' in FakeApi.seen["body"]
    assert b"ftypM4A" in FakeApi.seen["body"]
    assert b"private" not in FakeApi.seen["body"]


def test_api_errors_keep_the_video(tmp_path, monkeypatch, api, capsys):
    FakeApi.status, FakeApi.answer = 401, {"error": "bad key"}
    source = make_video(tmp_path / "raw.mp4", 5)
    (tmp_path / "raw.clean.srt").write_text("timed for an older cut")
    options = ["--transcribe", "api", "--api-url", api, "--overwrite"]
    assert run(monkeypatch, source, *options) == 1
    assert (tmp_path / "raw.clean.mp4").exists()
    assert not (tmp_path / "raw.clean.srt").exists()
    message = capsys.readouterr().err
    assert "401" in message and "bad key" in message and "secret" not in message


def test_missing_api_key_fails_before_any_work(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(vp.API_KEY_VARIABLE, raising=False)
    assert run(monkeypatch, tmp_path / "raw.mp4", "--transcribe", "api") == 2
    assert vp.API_KEY_VARIABLE in capsys.readouterr().err


def test_wrong_language_fails_before_any_work(tmp_path, monkeypatch, capsys):
    model = SimpleNamespace(supported_languages=["en", "tr"])
    monkeypatch.setattr(vp, "load_whisper", lambda name: model)
    assert run(monkeypatch, tmp_path / "raw.mp4", "--language", "turkish") == 2
    assert "turkish" in capsys.readouterr().err
