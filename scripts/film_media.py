"""Make a browser-playable release asset from a public Drive video original."""
import html
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

# Leave headroom below GitHub Releases' 2 GiB per-asset limit.
MAX_BYTES = 1_980_000_000
VIDEO_CONTAINERS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpeg,mpegts,flv,ogg,asf"
INPUT_POLICY = ["-protocol_whitelist", "file", "-format_whitelist", VIDEO_CONTAINERS]
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".ts", ".mpg", ".mpeg"}


def probe(path):
    command = [
        "ffprobe", "-v", "error", *INPUT_POLICY, "-of", "json",
        "-show_streams", "-show_format", str(path),
    ]
    info = json.loads(subprocess.check_output(command, text=True))
    video = next(
        (s for s in info["streams"] if s["codec_type"] == "video"
         and not s.get("disposition", {}).get("attached_pic")),
        None,
    )
    audio = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    duration = float(info["format"].get("duration") or 0)
    if not video or not 0 < duration < 24 * 60 * 60 or min(video["width"], video["height"]) <= 0:
        raise ValueError("No usable video stream or duration in the original")
    return video, audio, duration


def download(drive_id, destination):
    """Use the public download, then recover incomplete responses using advertised ranges."""
    import gdown
    import requests

    try:
        result = gdown.download(id=drive_id, output=str(destination), quiet=True, use_cookies=False)
        if result and destination.is_file():
            if zipfile.is_zipfile(destination):
                return
            probe(destination)
            return
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, requests.RequestException,
            gdown.exceptions.FileURLRetrievalError):
        pass

    with requests.Session() as session:
        shared = session.get(f"https://drive.google.com/file/d/{drive_id}/view", timeout=30)
        match = re.search(r"<title[^>]*>(.*?)</title>", shared.text, re.DOTALL | re.IGNORECASE)
        title = html.unescape(match[1])[:130] if match else "(none)"
        print(f"Drive share status={shared.status_code}, title={title}", flush=True)
        shared.raise_for_status()
        if "accounts.google.com" in shared.url:
            raise ValueError("The original requires sign-in")
        with destination.open("wb") as media:
            fetch_ranges(session, drive_id, media)


def fetch_ranges(session, drive_id, media):
    url = "https://drive.usercontent.google.com/download"
    params = {"id": drive_id, "export": "download", "confirm": "t"}
    offset = 0
    total = None
    while total is None or offset < total:
        headers = {"Range": f"bytes={offset}-{offset + 8 * 1024 ** 2 - 1}", "Accept-Encoding": "identity"}
        with session.get(url, params=params, headers=headers, stream=True, timeout=(15, 90)) as response:
            if "text/html" in response.headers.get("content-type", "") or response.status_code not in {200, 206}:
                raise ValueError(f"Drive did not return a public file (HTTP {response.status_code})")
            if response.status_code == 206:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("content-range", ""))
                if not match or int(match[1]) != offset:
                    raise ValueError("Drive returned the wrong range")
                expected, announced = int(match[2]) + 1, int(match[3])
                if not offset < expected <= announced or total is not None and announced != total:
                    raise ValueError("Drive returned inconsistent range boundaries")
                total = announced
            else:
                if offset:
                    raise ValueError("Drive ignored a continuation range")
                length = response.headers.get("content-length")
                expected = int(length) if length else None
            for chunk in response.iter_content(512 * 1024):
                media.write(chunk)
                offset += len(chunk)
            if expected is not None and offset != expected:
                raise ValueError("Incomplete download")
            if response.status_code == 200:
                return


def unpack_media(source):
    if not zipfile.is_zipfile(source):
        return source
    with zipfile.ZipFile(source) as archive:
        videos = [
            entry for entry in archive.infolist()
            if not entry.is_dir() and not entry.filename.startswith("__MACOSX/")
            and not Path(entry.filename).name.startswith("._")
            and Path(entry.filename).suffix.lower() in VIDEO_EXTENSIONS
        ]
        if len(videos) != 1:
            raise ValueError("Cannot identify a single video inside the archive")
        if videos[0].file_size > 6_000_000_000:
            raise ValueError("Archive is larger than the import runner's workspace")
        output = source.with_name("original-video")
        with archive.open(videos[0]) as original, output.open("wb") as out:
            shutil.copyfileobj(original, out, length=1024 * 1024)
    return output


def convert(source, destination):
    video, audio, seconds = probe(source)
    source_size = source.stat().st_size
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror", "-y",
        *INPUT_POLICY, "-i", str(source), "-map", f"0:{video['index']}",
    ]
    if audio:
        command.extend(["-map", f"0:{audio['index']}"])
    compatible = video["codec_name"] == "h264" and video.get("pix_fmt") in {"yuv420p", "yuvj420p"}
    if compatible and source_size < MAX_BYTES - 10_000_000:
        command.extend(["-c:v", "copy"])
    else:
        max_rate = math.floor((MAX_BYTES - 32_000_000) * 8 / seconds) - (192_000 if audio else 0)
        rate = min(max_rate, int(video.get("bit_rate") or 18_000_000))
        if rate <= 0:
            raise ValueError("Cannot fit an uninterrupted playable edition in a release asset")
        command.extend([
            "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", "-b:v", str(rate),
            "-maxrate", str(rate), "-bufsize", str(rate * 2),
        ])
    if audio:
        command.extend(["-c:a", "copy"] if audio["codec_name"] == "aac" else ["-c:a", "aac", "-b:a", "160k"])
    subprocess.run([*command, "-movflags", "+faststart", str(destination)], check=True)

    playable, output_audio, duration = probe(destination)
    if (playable["width"], playable["height"]) != (video["width"], video["height"]):
        raise ValueError("Converted video dimensions differ from the source")
    if abs(duration - seconds) > min(3, max(.25, seconds * .01)) or bool(audio) != bool(output_audio):
        raise ValueError("Converted streams or duration differ from the source")
    size = destination.stat().st_size
    if not 0 < size < MAX_BYTES:
        raise ValueError("Converted video exceeds the release asset limit")
    with destination.open("rb") as output:
        if b"moov" not in output.read(1024):
            raise ValueError("Converted video is missing a fast-start header")
    # Stream copy can preserve a corrupted packet. Decode the complete result before publication.
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", *INPUT_POLICY, "-i", str(destination),
        "-map", "0:v:0", "-map", "0:a:0?", "-f", "null", "-",
    ], check=True)
    return {
        "width": playable["width"], "height": playable["height"], "duration": round(duration, 3),
        "bytes": size, "quality": "4K" if playable["height"] >= 2160 else f"{playable['height']}p",
        "mimeType": "video/mp4",
    }
