#!/usr/bin/env python3
"""Refresh the XMAX public resource kit. Publish this working tree only on successful exit."""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path
from urllib.parse import urlsplit

from notion_catalog import ROOT, compile_catalog, youtube_id


def curl(arguments, data=None):
    return subprocess.run(
        ["curl","--silent","--show-error","--fail","--location","--proto","=https","--proto-redir","=https",
         "--retry","3","--retry-delay","2","--retry-all-errors","--connect-timeout","15","--max-time","90",*arguments],
        input=data, stdout=subprocess.PIPE, check=True
    ).stdout


def read_blocks(root_id=ROOT):
    # Public Notion web reader. The official integrations API requires a secret and explicit page sharing.
    def read(endpoint,payload):
        content=curl(["-H","Content-Type: application/json","--data-binary","@-","https://app.notion.com/api/v3/"+endpoint],json.dumps(payload).encode())
        result=json.loads(content)["recordMap"]["block"]
        records={}
        for key,wrapper in result.items():
            record=wrapper.get("value",{}).get("value",{})
            if record and record.get("alive",True):
                if record["id"]!=key or str(uuid.UUID(key))!=key:
                    raise ValueError("Invalid block ID returned by Notion")
                records[key]=record
        return records
    all_blocks=read("loadPageChunk",dict(pageId=root_id,limit=100,cursor={"stack":[]},chunkNumber=0,verticalColumns=False))
    space=all_blocks[root_id]["space_id"]
    visited=set()
    queue={root_id}
    while queue:
        ids=sorted(queue - all_blocks.keys())
        for offset in range(0,len(ids),100):
            batch=ids[offset:offset+100]
            all_blocks.update(read("syncRecordValues",{"requests":[dict(pointer=dict(table="block",id=k,spaceId=space),version=-1) for k in batch]}))
            if not all(i in all_blocks for i in batch): raise RuntimeError("Notion returned an incomplete or private subtree")
        visited.update(queue)
        queue={k for i in queue for k in all_blocks[i].get("content",[])}-visited
    return {i:all_blocks[i] for i in visited}


def read_catalog(site):
    text=(site/"catalog.js").read_text("utf-8").strip()
    prefix="window.XMAX_CATALOG"
    if not text.startswith(prefix):raise ValueError("Unexpected catalog format")
    return json.loads(text.partition("=")[2].strip().removesuffix(";"))


def managed(path):
    return bool(re.fullmatch(r"(?:docs|thumbs|previews)/[0-9a-f-]{36}\.[a-z0-9]{1,10}",path or ""))


def local_assets(item):
    return {path for key in ("download","preview","thumb") if managed(path:=item.get(key,""))}


def asset_key(item):
    return item.get("original") or (youtube_id(item["source"]) if item["category"]=="video" else "")


def write_xlsx(source,target,title,lang="zh-CN"):
    from openpyxl import load_workbook
    book=load_workbook(source,read_only=True,data_only=True)
    css="body{font:16px/1.5 system-ui,sans-serif;margin:2em;color:#222}table{border-collapse:collapse}td{border:1px solid #ccc;padding:.45em;text-align:left;white-space:pre-wrap}section{overflow:auto}h1{font-size:1.4em}"
    with target.open("w",encoding="utf-8") as out:
        out.write('<!doctype html><html lang="'+lang+'"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+escape(title)+'</title><style>'+css+'</style><h1>'+escape(title)+'</h1>')
        for sheet in book.worksheets:
            out.write("<section><h2>"+escape(sheet.title)+"</h2><table>")
            for row in sheet.values:
                out.write("<tr>"+"".join("<td>"+escape(str(v) if v is not None else "")+"</td>" for v in row)+"</tr>")
            out.write("</table></section>")
        out.write("</html>")
    book.close()


def resize(source,target):
    from PIL import Image,ImageOps
    with Image.open(source) as image:
        im=ImageOps.exif_transpose(image)
        im.thumbnail((768,768),Image.Resampling.LANCZOS)
        im.save(target,format="WEBP",quality=80,method=4)


def fetch_asset(url,target):
    curl(["--output",str(target),url])
    if not target.stat().st_size:raise RuntimeError(f"Empty file received for {target.name}")


def render_assets(item,stage,files):
    paths=local_assets(item)
    for path in paths:(stage/path).parent.mkdir(exist_ok=True,parents=True)
    if not paths:return
    with tempfile.TemporaryDirectory(dir=stage.parent) as temp:
        key=item["id"]
        ext=item["format"].lower()
        source=Path(temp)/("original."+ext)
        cached=(files/(key+"."+ext)) if files else None
        if item["category"]=="video":
            yt=youtube_id(item["source"])
            fetch_asset("https://i.ytimg.com/vi/"+yt+"/hqdefault.jpg",source)
        elif cached and cached.is_file():shutil.copyfile(cached,source)
        else:
            url=item["original"]
            # For remote originals, keep only the preview thumbnail in git.
            if item["category"]=="poster" and url.startswith("https://app.notion.com/signed/"):
                url=url.replace("/signed/","/image/",1)+"&width=768"
            fetch_asset(url,source)
        doc=next((p for p in paths if p.startswith("docs/")),"")
        if doc:
            with source.open("rb") as handle:magic=handle.read(24)
            expected={"pdf":b"%PDF-","xlsx":b"PK","docx":b"PK","pptx":b"PK"}
            if ext in expected and expected[ext] not in magic:raise RuntimeError("Invalid source file: "+item["fileName"])
            shutil.copyfile(source,stage/doc)
        if item.get("thumb") in paths:
            if ext=="pdf":
                prefix=Path(temp)/"first"
                subprocess.run(["pdftoppm","-f","1","-l","1","-singlefile","-scale-to","768","-png",str(source),str(prefix)],check=True,stdout=subprocess.DEVNULL)
                source=prefix.with_suffix(".png")
            resize(source,stage/item["thumb"])
        if item.get("preview","").startswith("previews/"):
            write_xlsx(source,stage/item["preview"],item["title"])


def run(site,blocks,files,dry_run=False):
    previous=read_catalog(site)
    new=compile_catalog(blocks,previous)
    prior={i["id"]:i for i in previous["items"]}
    old_paths={p for i in previous["items"] for p in local_assets(i)}
    new_paths={p for i in new["items"] for p in local_assets(i)}
    changed=[]
    for item in new["items"]:
        needed=local_assets(item)
        if not needed:continue
        old=prior.get(item["id"],{})
        if not old or asset_key(old)!=asset_key(item) or not all((site/p).is_file() and (site/p).stat().st_size for p in needed):
            changed.append(item)
    with tempfile.TemporaryDirectory(prefix="xmax-sync-",dir=site.parent) as temp:
        stage=Path(temp)
        with ThreadPoolExecutor(5) as pool:list(pool.map(lambda i:render_assets(i,stage,files),changed))
        if previous!=new:
            (stage/"catalog.js").write_text("window.XMAX_CATALOG = "+json.dumps(new,ensure_ascii=False,indent=2)+";\n","utf-8")
        index=stage/"article-index.csv"
        with index.open("w",encoding="utf-8-sig",newline="") as f:
            out=csv.writer(f);out.writerow(["日期","组别","标题","平台","原始URL"])
            for i in new["items"]:
                if i["category"]=="article":
                    out.writerow([i.get("date",""),i["group"],i["title"],i["format"],i["source"]])
        for path in new_paths:
            if not (stage/path).is_file() and not (site/path).is_file():raise ValueError("Missing file: "+path)
        for item in new["items"]:
            for key in ("nativeVideo","poster"):
                if item.get(key) and not (site/item[key]).is_file():raise ValueError("Missing native film asset: "+item[key])
        # Only managed generated resources are touched. GitHub commits after the entire build succeeds.
        updates=0
        for generated in sorted(stage.rglob("*")):
            if not generated.is_file():continue
            target=site/generated.relative_to(stage)
            if target.is_file() and target.read_bytes()==generated.read_bytes():continue
            if not dry_run:
                target.parent.mkdir(parents=True,exist_ok=True)
                os.replace(generated,target)
            updates+=1
        for stale in sorted(old_paths-new_paths):
            if not dry_run:
                (site/stale).unlink(missing_ok=True)
        print(f"{len(blocks)} blocks, {len(new['items'])} entries, {len(changed)} refreshed media records, {updates} changed files, {len(old_paths-new_paths)} obsolete files.")
        return updates+len(old_paths-new_paths)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-dir",type=Path,default=Path.cwd())
    parser.add_argument("--snapshot",type=Path,help="Read a local block-tree fixture instead of the public Notion page.")
    parser.add_argument("--files",type=Path,help="Optional directory with already downloaded attachments for offline verification.")
    parser.add_argument("--dry-run",action="store_true",help="Validate all proposed changes without modifying the site directory.")
    args=parser.parse_args()
    run(args.site_dir.resolve(),json.loads(args.snapshot.read_text()) if args.snapshot else read_blocks(),args.files,args.dry_run)
