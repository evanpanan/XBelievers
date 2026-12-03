"""Mirror newly listed or replaced public Drive films into the existing media release."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import parse_qs, urlsplit

from film_media import convert, download, unpack_media
from notion_catalog import youtube_id
from sync_notion import read_catalog

RELEASE = "xmax-official-media-2026-12-v1"
PLAYBACK = ("src", "manifest", "width", "height", "duration", "bytes", "quality", "mimeType", "audio")


def drive_id(url):
    parsed = urlsplit(url)
    if parsed.hostname not in {"drive.google.com", "drive.usercontent.google.com"}:
        return None
    match = re.search(r"/d/([\w-]+)(?:/|$)", parsed.path)
    key = match[1] if match else parse_qs(parsed.query).get("id", [""])[0]
    return key if re.fullmatch(r"[a-zA-Z0-9_-]{10,120}", key) else None


def listed_films(site):
    catalogs = {"zh": read_catalog(site)}
    for path in sorted((site / "locales/catalogs").glob("*.json")):
        catalogs[path.stem] = json.loads(path.read_text())
    rows = {}
    for lang, catalog in catalogs.items():
        for item in catalog["items"]:
            if item["category"] != "video":
                continue
            video = youtube_id(item["source"])
            drive = drive_id(item.get("originalDownload") or item.get("download", ""))
            if not video or not drive:
                continue
            key = f"{lang}:{video}"
            if key in rows and rows[key]["driveId"] != drive:
                raise ValueError(f"Conflicting public originals for {key}")
            rows[key] = {"driveId": drive, "title": item["title"], "edition": lang}
    return rows


def verified(entry):
    return bool((entry.get("src") or entry.get("manifest")) and entry.get("quality"))


def pending(rows, manifest):
    return {
        key: row for key, row in rows.items()
        if not verified(manifest.get(key, {})) or manifest[key].get("driveId") != row["driveId"]
    }


def align_fallbacks(manifest):
    for entry in manifest.values():
        base = manifest.get(entry.get("fallbackKey"), {})
        if not base or base.get("fallbackKey") or not verified(base):
            continue
        for k in PLAYBACK:
            if k in base:
                entry[k] = base[k]
            else:
                entry.pop(k, None)
        entry["servedDriveId"] = base.get("driveId")
        entry["edition"] = base.get("edition", entry.get("fallbackLocale"))


class Release:
    def __init__(self, repo):
        self.repo = repo
        self.release_id = self.gh("view", RELEASE, "--json", "databaseId", "--jq", ".databaseId").strip()
        self.assets = self.inventory()

    def gh(self, *args):
        return subprocess.check_output(["gh", "release", *args, "--repo", self.repo], text=True)

    def inventory(self):
        url = f"repos/{self.repo}/releases/{self.release_id}/assets?per_page=100"
        pages = json.loads(subprocess.check_output(["gh", "api", "--paginate", "--slurp", url], text=True))
        return {asset["name"]: asset for page in pages for asset in page}

    def import_film(self, key, row):
        # A replacement gets a new URL, so a failed/retried upload cannot invalidate a live film.
        stem = "auto-" + key.replace(":", "-") + "-" + row["driveId"]
        filename = stem + ".mp4"
        side_name = stem + ".json"
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            side = folder / side_name
            asset = self.assets.get(filename)
            if asset and side_name in self.assets:
                self.gh("download", RELEASE, "--pattern", side_name, "--dir", str(folder))
                record = json.loads(side.read_text())
                if (record.get("driveId") == row["driveId"] and record.get("bytes") == asset["size"]
                        and record.get("sha256") == asset.get("digest") and verified(record)):
                    return {**record, **row}
                raise ValueError("Existing release sidecar does not match its immutable asset")
            if side.exists():
                side.unlink()
            input_file = folder / "original"
            movie = folder / filename
            download(row["driveId"], input_file)
            info = convert(unpack_media(input_file), movie)
            with movie.open("rb") as stream:
                digest = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
            # A prior run may have finished the upload but stopped before saving its sidecar.
            # An unreferenced orphan may be replaced; a complete published pair is never overwritten.
            if not asset or asset.get("digest") != digest:
                self.gh("upload", RELEASE, str(movie), *(["--clobber"] if asset else []))
            self.assets = self.inventory()
            asset = self.assets[filename]
            if asset.get("digest") != digest or asset["size"] != info["bytes"]:
                raise ValueError("Uploaded film failed release size/digest verification")
            record = {k: info[k] for k in PLAYBACK if k in info}
            record.update(row, src=f"https://github.com/{self.repo}/releases/download/{RELEASE}/{filename}", sha256=digest)
            side.write_text(json.dumps(record, ensure_ascii=False))
            self.gh("upload", RELEASE, str(side), *(["--clobber"] if side_name in self.assets else []))
            return record


def synchronize(site, dry_run=False, repository=None, release_factory=Release):
    path = site / "assets/films.json"
    before = json.loads(path.read_text())
    manifest = deepcopy(before)
    rows = listed_films(site)
    queue = pending(rows, manifest)
    align_fallbacks(manifest)
    needed = bool(queue or manifest != before)
    print(f"{len(rows)} public Drive editions, {len(queue)} new/replaced originals.")
    for key in queue:
        print("Queued:", key)
    if dry_run:
        return needed, []
    failed = []
    if queue:
        if not repository:
            raise ValueError("Set GITHUB_REPOSITORY or pass --repo")
        release = release_factory(repository)
        for key, row in queue.items():
            try:
                manifest[key] = release.import_film(key, row)
            except Exception as e:
                # Avoid logging signed URLs or tokens from HTTP clients.
                failed.append(key)
                print(f"::warning::{key} could not be imported ({type(e).__name__}); retained previous playback.")
    align_fallbacks(manifest)
    if before != manifest:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
            f.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
            tmp = Path(f.name)
        tmp.replace(path)
    return needed, failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-dir", type=Path, default=Path("public"))
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY"))
    parser.add_argument("--dry-run", action="store_true", help="List changes without network access or writes.")
    args = parser.parse_args()
    needed, failed = synchronize(args.site_dir, args.dry_run, args.repo)
    if args.dry_run and os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print("needed=" + str(needed).lower(), file=output)
    if failed:
        print(f"::warning::{len(failed)} original(s) pending; the next scheduled sync retries automatically.")
