# videoprep

[![CI](https://github.com/Furkanhq/videoprep/actions/workflows/ci.yml/badge.svg)](https://github.com/Furkanhq/videoprep/actions/workflows/ci.yml)

One command that turns a raw recording into something you can edit or publish. It

1. cuts the dead air,
2. brings the sound to an even, standard loudness,
3. writes an `.srt` subtitle file that matches the shortened video.

```console
$ videoprep raw.mp4
loading the speech model (the first run downloads it)
raw.mp4
  cuts      0:39 -> 0:24, 5 parts kept, 39% removed (below -54 dB)
  loudness  -30.8 -> -14.0 LUFS
  video     raw.clean.mp4
  subtitles raw.clean.srt (7 entries)
```

The original file is never changed.

## Install

You need [ffmpeg](https://ffmpeg.org/download.html) (`brew install ffmpeg`,
`apt install ffmpeg` or `choco install ffmpeg`) and
[uv](https://docs.astral.sh/uv/getting-started/installation/), which downloads Python if it
is missing. Then:

```bash
uv tool install https://github.com/Furkanhq/videoprep/archive/main.zip
```

If you already have Python 3.10 or newer, [pipx](https://pipx.pypa.io/) works too:
`pipx install https://github.com/Furkanhq/videoprep/archive/main.zip`.

## Use

```bash
videoprep raw.mp4                          # everything, with the defaults
videoprep *.mov -o finished                # many files, results in another folder
videoprep raw.mp4 --dry-run                # only show what would be cut
videoprep raw.mp4 --language tr            # skip language detection
videoprep raw.mp4 --transcribe none        # no subtitles
videoprep raw.mp4 --no-cut                 # keep the pauses and the original picture
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--min-silence` | `0.6` | Shortest pause to cut, in seconds |
| `--padding` | `0.15` | Pause to keep on each side of speech, in seconds. Words fade out slowly, so most of it goes after them |
| `--threshold` | automatic | Silence level in dB, for example `-40` |
| `--lufs` | `-14` | Target loudness: -14 suits YouTube, -16 podcasts, -23 European TV |
| `--model` | `small` | Whisper model, for example `large-v3-turbo` for better accuracy |
| `--crf`, `--preset` | `18`, `medium` | H.264 quality and speed |

`videoprep --help` lists the rest.

## Subtitles: local or API

**Local** is the default. It runs [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
on your machine, so the recording never leaves it. The first run downloads the model
(about 480 MB for `small`).

**API** is faster on a slow computer. It works with any service that offers the OpenAI
transcription format with timestamps; the default is [Groq](https://console.groq.com):

```bash
export VIDEOPREP_API_KEY=...
videoprep raw.mp4 --transcribe api
```

Only the sound of the finished video is uploaded, without its title, location or other
metadata. Use `--api-url` and `--model` for another service. The model has to return
timestamps as `verbose_json`: OpenAI's `whisper-1` does, but OpenAI
[retires it on 26 February 2027](https://developers.openai.com/api/docs/deprecations), and
its newer models do not offer this format.

## How it works

- **Finding pauses.** The loudness of every 20 ms is measured, and the silence level is set
  between the background noise and the voice of that recording. A fixed level would
  cut words in a quiet recording and miss pauses in a noisy one.
- **Cutting.** Cuts are placed on whole video frames, and the sound is cut at the matching
  sample, so picture and sound cannot drift apart. The tests check this on a video cut into
  51 parts, at 25, 29.97 and 60 frames per second.
- **Loudness.** One constant gain for the whole video, measured after cutting, with a limiter for
  the peaks. The balance between loud and quiet passages stays as you recorded it. With very
  strong peaks the result can stay a little below the target; the output shows the level reached.
- **Subtitles.** The speech is transcribed from the finished video. Entries break at
  sentences, commas and pauses, with two lines at most.

## Limits

- It finds quiet, not boredom: "um", typing, clicks and background music are sound, so they stay.
- When voice and background noise are almost equally loud, nothing is cut. Pauses can also stay
  when the microphone was muted for a while. Set `--threshold` yourself in both cases.
- A second voice that is much quieter than the first can lose the ends of words. `--padding 0.25`
  prevents most of that.
- Only the first video and the first audio track are used.
- Video with cuts is re-encoded as 8-bit H.264. HDR recordings lose their HDR look.
- The API accepts up to 25 MB, about 100 minutes of speech. Longer videos need the local engine.

## Development

```bash
pip install -e . pytest ruff
pytest
```

## License

[MIT](LICENSE)
