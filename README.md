# yt-helper

Download YouTube and BiliBili video or audio and generate timestamped TXT/SRT
transcripts from captions or local Qwen3-ASR speech recognition. Both sites have
a built-in backend with `yt-dlp` as fallback; other sites supported by `yt-dlp`
use the `yt-dlp` backend.

## Installation

Requirements:

- [uv](https://docs.astral.sh/uv/).
- `ffmpeg` and `ffprobe` on `PATH`.
- A supported JavaScript runtime for YouTube player challenges handled by
  `yt-dlp`. See the [EJS setup guide](https://github.com/yt-dlp/yt-dlp/wiki/EJS).
  The `yt-dlp[default]` dependency includes the EJS solver.

Install from the repository root:

```bash
uv tool install .
yt-helper --help
```

If the command is unavailable, run `uv tool update-shell` and restart your shell.
After local changes, reinstall with `uv tool install --force .`.

The first ASR run downloads `Qwen/Qwen3-ASR-1.7B`; alignment also downloads
`Qwen/Qwen3-ForcedAligner-0.6B` when needed. Caption-only transcription does not
load these models. ASR detects languages automatically and uses CUDA when
available, otherwise CPU.

## Commands

| Command                       | Purpose                                                                            |
| ----------------------------- | ---------------------------------------------------------------------------------- |
| `yt-helper download [URL]`    | Download a video or playlist.                                                      |
| `yt-helper info [URL]`        | Show metadata and streams; preview download plans on the built-in backends.        |
| `yt-helper batch [FIRST_URL]` | Collect URLs interactively, then download them.                                    |
| `yt-helper transcribe [URL]`  | Transcribe a video or each video in a playlist.                                    |
| `yt-helper check URL`         | Compare a built-in backend with `yt-dlp` and probe selected streams.               |
| `yt-helper cache [--clear]`   | Show cache location and size, or delete cached intermediate results.               |

Append `--help` to any command for CLI help. Running `yt-helper` without a
command starts an interactive download. Omitting the URL from `download`,
`info`, or `transcribe` also prompts for it.

## Options

### Download and batch

| Option                 | Values / meaning                                                         | Default                 |
| ---------------------- | ------------------------------------------------------------------------ | ----------------------- |
| `--mode`, `-m`         | `full-video`, `visual-only` (no audio), `audio`                          | `full-video`            |
| `--video-format`, `-v` | `mp4`, `mkv`, `webm`; video modes only                                   | `mp4`                   |
| `--audio-format`, `-f` | `wav`, `flac`, `m4a`, `mp3`; audio mode only                             | `wav`                   |
| `--output-dir`, `-o`   | Destination directory                                                    | `~/Downloads/yt-helper` |
| `--playlist`           | Process the whole playlist associated with a video link; `download` only | Off                     |
| `--start`              | Start time; `download` only                                              | Beginning               |
| `--end`                | End time; `download` only                                                | End of video            |
| `--help`               | Show command help                                                        | —                       |

### Transcription

| Option                   | Values / meaning                                                                        | Default                    |
| ------------------------ | --------------------------------------------------------------------------------------- | -------------------------- |
| `--output-dir`, `-d`     | Transcript destination directory                                                        | `~/Downloads/yt-helper`    |
| `--output`, `-o`         | Explicit output file; unavailable for playlists                                         | Named after the video      |
| `--format`               | `txt` or `srt`; selected independently of the output filename                           | `txt`                      |
| `--captions`             | `manual`: human-made captions; `auto`: also allow generated captions; `none`: force ASR | `manual`                   |
| `--lang`                 | Caption language, e.g. `en` or `zh-TW`; does not force the ASR language                 | Prefer the spoken language |
| `--align` / `--no-align` | Align recognised text to audio, or use estimated timestamps                             | `--align`                  |
| `--fill-gaps`            | Keep captions and recognise uncaptioned stretches of at least 30 seconds                | Off                        |
| `--playlist`             | Process the whole playlist associated with a video link                                 | Off                        |
| `--start`                | Start time                                                                              | Beginning                  |
| `--end`                  | End time                                                                                | End of video               |
| `--help`                 | Show command help                                                                       | —                          |

## Examples

Quote URLs to protect shell characters such as `?` and `&`.

```bash
# Download full video (MP4), video without audio, or audio only.
yt-helper download "https://youtu.be/dQw4w9WgXcQ"
yt-helper download --mode visual-only --video-format mkv "https://youtu.be/dQw4w9WgXcQ"
yt-helper download --mode audio --audio-format m4a "https://youtu.be/dQw4w9WgXcQ"

# Transcribe using captions when suitable, or force ASR with SRT output.
yt-helper transcribe "https://youtu.be/dQw4w9WgXcQ"
yt-helper transcribe --captions none --format srt --output ./transcript.srt \
  "https://youtu.be/dQw4w9WgXcQ"

# Select a time range, or transcribe a playlist (replace PLAYLIST_ID).
yt-helper download --start 1:00 --end 2:00 "https://youtu.be/dQw4w9WgXcQ"
yt-helper transcribe --output-dir ./transcripts \
  "https://www.youtube.com/playlist?list=PLAYLIST_ID"

# BiliBili: one part, or every part of the video (replace BV_ID).
yt-helper transcribe "https://www.bilibili.com/video/BV_ID?p=2"
yt-helper download --playlist "https://www.bilibili.com/video/BV_ID"
```

## Usage notes

- **Output paths:** use `--output-dir` across commands. The shorthand `-o`
  selects a directory for downloads and a file for transcription.
- **Playlists:** playlist-only URLs process the whole list. Video links with a
  playlist ID process one video unless `--playlist` is supplied. Batch mode
  requires a playlist-only URL to queue a whole list. Playlist transcription
  continues after individual failures and fails if no videos succeed.
- **BiliBili:** the built-in backend handles `bilibili.com/video/BV...` links,
  including `?p=N` parts. `--playlist` processes every part of a multi-part
  video, or the collection a single-part video belongs to. It works as an
  anonymous visitor: quality is what BiliBili offers without a login (often
  480p, sometimes 720p) and subtitles are usually withheld, so transcripts
  normally come from ASR. Bangumi, courses, live streams, `av` ids, and
  `b23.tv` short links use `yt-dlp`.
- **Time ranges:** accept seconds (`90`), colon notation (`1:30`), or units
  (`1h2m3s`). `--end` must be later than `--start`. Ranges require a built-in
  backend and an indexed stream; no `yt-dlp` fallback is available.
  Video may begin at the segment boundary before `--start`. URL timestamps
  do not trim media.
- **Captions:** on the built-in backend, captions spanning less than 60% of the
  requested duration are replaced by ASR unless `--fill-gaps` is set.
  Automatic captions and gap filling require this backend; fallback
  transcription uses manual captions or ASR.
- **Transcripts:** timestamps refer to the original video, including for ranges.
  TXT uses `[12.3s] text`; `[~12.3s]` marks estimated timing when alignment is
  disabled or fails. SRT omits the `~` marker. During full ASR on the built-in
  backend, live text is saved to `<output>.partial` until completion.

## Cache and troubleshooting

The built-in backends reuse completed transfer chunks and recognition
units after interruptions. Repeat the same command to resume available work.
Eligible full-length failures fall back to `yt-dlp`; unavailable content is
final. The built-in YouTube backend opens the watch page like a browser and
sends the visitor id it receives with its player requests (cached for a few
hours in the cache directory). It does not solve JavaScript challenges or
generate PO tokens; a video that still asks for verification goes to `yt-dlp`. The built-in BiliBili backend
does not log in or work around risk-control refusals (HTTP 412).

Intermediate results are stored in `~/.cache/yt-helper`, or
`$XDG_CACHE_HOME/yt-helper` when set. `yt-helper cache --clear` removes reusable
progress, but keeps output files and separately cached model weights.

For YouTube or BiliBili failures, run `yt-helper check "URL"` to compare backends. To update
`yt-dlp` and reinstall the CLI:

```bash
uv sync --upgrade-package yt-dlp
uv tool install --force .
```

`uv sync` alone updates the project environment, not the installed CLI.

## Development

```bash
uv sync --extra test
uv run yt-helper --help
uv run pytest
```

## License

[MIT](LICENSE).
