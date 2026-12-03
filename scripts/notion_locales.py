"""Publish the actual materials in each language edition linked by the public Notion kit."""
import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import re
import subprocess
import tempfile
import unicodedata
from urllib.parse import urlsplit
from uuid import UUID

from notion_catalog import ROOT, attachment_url, english_original, links, value, valid_url, youtube_id
from sync_notion import curl, read_blocks, resize, write_xlsx


LANG_NAMES = {
    "en": "English", "ko": "한국인", "es": "Español", "ar": "عربي", "vi": "Tiếng Việt",
    "ja": "日本語", "th": "ภาษาไทย", "he": "עִברִית",
}
HEADERS = {
    "en": ["Date","Group","Title","Platform","Original URL"],
    "ko": ["날짜","분류","제목","플랫폼","원문 URL"],
    "es": ["Fecha","Grupo","Título","Plataforma","URL original"],
    "ar": ["التاريخ","المجموعة","العنوان","المنصة","الرابط الأصلي"],
    "vi": ["Ngày","Nhóm","Tiêu đề","Nền tảng","URL gốc"],
    "ja": ["日付","分類","タイトル","掲載元","原文URL"],
    "th": ["วันที่","หมวดหมู่","ชื่อเรื่อง","แพลตฟอร์ม","URL ต้นฉบับ"],
    "he": ["תאריך","קבוצה","כותרת","פלטפורמה","קישור למקור"],
}


def notion_page_id(url):
    if (urlsplit(url).hostname or "") not in {"www.notion.so","app.notion.com","notion.so"}:
        return None
    match = re.search(r"([0-9a-f]{32}|[0-9a-f-]{36})/?$",urlsplit(url).path)
    return str(UUID(match[1])) if match else None


def sources(primary):
    by_name = {label.strip():lang for lang,label in LANG_NAMES.items()}
    editions = {}
    for key in primary[ROOT]["content"]:
        for label,url in links(primary[key]):
            code = by_name.get(label.strip())
            if code and notion_page_id(url):
                editions[code] = (notion_page_id(url),url.split("?")[0])
    missing = LANG_NAMES.keys() - editions.keys()
    if missing:
        raise ValueError("Missing language edition links on the source page: "+", ".join(sorted(missing)))
    return editions


def compile_edition(blocks,root_id,source_url,lang,edition_ids):
    items, navigation, article_links = [], [], []
    included_media = set()
    known_kinds = {"file","image","pdf","video"}
    root=blocks[root_id]

    def children(block):
        return [blocks[i] for i in block.get("content",[])]

    def title(block):
        return unicodedata.normalize("NFC",value(block).lstrip("🔵").strip())

    def add(block,category,name,group,**metadata):
        item = dict(id=block["id"],category=category,title=name,group=group,format="",
                    source=source_url+"#"+block["id"].replace("-",""),download="",preview="",
                    thumb="",description="",blockId=block["id"])
        item.update(metadata)
        items.append(item)
        return item

    def file(block,path,siblings):
        name=value(block) or value(block,"source").split(":")[-1]
        original=attachment_url(block)
        download=original+"&download=true" if original.startswith("https://app.notion.com/signed/") else original
        ext=Path(name).suffix.lstrip(".").lower()
        stem=unicodedata.normalize("NFC",Path(name).stem.strip(" _"))
        group=path[-1] if path else ""
        is_poster=block["type"]=="image"
        category="poster" if is_poster else "document"
        preview=original
        thumb=""
        if is_poster:
            thumb=original.replace("/signed/","/image/",1)+"&width=640" if "/signed/attachment" in original else original
        elif ext=="pdf":
            thumb=f"locales/media/{lang}/{block['id']}.webp"
        elif ext=="xlsx":
            preview=f"locales/media/{lang}/{block['id']}.html"
        if not is_poster and len(path)>1 and len([s for s in siblings if s["type"] in known_kinds])==1:
            display=path[-1]
            group=path[-2]
        else:
            display=(f"{path[0]} {stem}" if is_poster and path and re.fullmatch(r"[\d().]+",stem) else stem)
        m=re.search(r"(?<!\d)(20\d{2}[.\-/]\d{1,2}[.\-/]\d{1,2})(?!\d)",name)
        item=add(block,category,display,group,format=ext.upper(),download=download,preview=preview,
                 thumb=thumb,original=original,fileName=name,size=value(block,"size"))
        if m: item["date"]=m[1]
        included_media.add(block["id"])

    def video(block,path,siblings):
        src=value(block,"source")
        yt=youtube_id(src)
        if not valid_url(src):
            src=attachment_url(block)
        title_hint=title(block) or (path[-1] if len(path)>1 else block.get("format",{}).get("link_title")) or src
        external=[u for sibling in siblings if sibling["type"]=="text" for _,u in links(sibling)]
        download=next((u for u in external if urlsplit(u).hostname=="drive.google.com"),"")
        item=add(block,"video",title_hint,path[0] if path else "",format="YouTube" if yt else "MP4",source=src,
                 preview="https://www.youtube-nocookie.com/embed/"+yt if yt else src,download=download,
                 thumb=f"https://i.ytimg.com/vi/{yt}/hqdefault.jpg" if yt else "")
        if original := english_original(block): item["englishVideoId"] = original
        if download: item["downloadProvider"]="Google Drive"
        included_media.add(block["id"])

    def articles(members,group):
        pending=[]
        for block in members:
            rows=links(block)
            href=value(block,"link") or value(block,"source")
            if not rows and valid_url(href): rows=[(title(block),href)]
            label=re.sub(r"https?://\S+","",title(block)).strip()
            if label: pending.append(label)
            if not rows: continue
            combined=" ".join(pending)
            pending.clear()
            m=re.match(r"^【([^】]+)】\s*(.*)",combined,re.S)
            date,heading=m.groups() if m else ("",combined)
            for idx,(anchor,src) in enumerate(rows):
                host=urlsplit(src).hostname
                platform="X" if host in {"x.com","twitter.com","www.x.com"} else host
                headline=heading if len(rows)==1 else anchor
                item=add(block,"article",headline or src,group,source=src,format=platform,date=date)
                if idx: item["id"]+=f"-{idx+1}"
                article_links.append(src)
        if pending:raise ValueError(f"{lang}: article heading is missing its URL ({pending[-1]})")

    def walk(block,path,siblings):
        kind=block["type"]
        if kind in {"file","pdf","image"}: file(block,path,siblings);return
        if kind=="video": video(block,path,siblings);return
        members=children(block)
        if members:
            label=title(block)
            nested=path+[label] if label else path
            text_types={"text","header","sub_header","sub_sub_header","bookmark","bulleted_list","numbered_list"}
            if all(m["type"] in text_types for m in members) and any(links(m) or value(m,"link") for m in members):
                articles(members,nested[-1] if nested else "")
            else:
                for member in members:walk(member,nested,members)
            return
        if kind=="text" and any(s["type"]=="video" for s in siblings):return
        rows=links(block)
        href=value(block,"link") or value(block,"source")
        if valid_url(href) and not rows:rows=[(title(block),href)]
        for label,url in rows:
            target=edition_ids.get(notion_page_id(url))
            navigation.append(dict(title=label or urlsplit(url).hostname,url="?lang="+target if target else url,group="language" if target else "related"))

    tops=children(root)
    for block in tops:walk(block,[],tops)
    expected={i for i,b in blocks.items() if b["type"] in known_kinds}
    if expected!=included_media or len(items)!=len({i["id"] for i in items}) or not items:
        raise ValueError(f"{lang}: incomplete media catalog or duplicate entries")
    source_articles=[u for b in blocks.values() for _,u in links(b) if urlsplit(u).hostname in {"x.com","www.x.com","twitter.com","mp.weixin.qq.com"}]
    if Counter(source_articles)-Counter(article_links):
        raise ValueError(f"{lang}: an external source article was not indexed")
    date=max(b["last_edited_time"] for b in blocks.values())
    return dict(items=items,links=navigation,sourceUpdatedAt=date,sourceUrl=source_url)


def local_path(item):
    for key in ("thumb","preview"):
        path=item.get(key,"")
        if re.fullmatch(r"locales/media/(?:en|ko|es|ar|vi|ja|th|he)/[0-9a-f-]{36}\.(?:webp|html)",path):
            return path
    return None


def make_preview(item,stage,lang):
    path=stage/local_path(item)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=stage.parent) as temp:
        source=Path(temp)/("original."+item["format"].lower())
        curl(["-o",str(source),item["original"]])
        if path.suffix==".html":write_xlsx(source,path,item["title"],lang)
        else:
            first=Path(temp)/"cover"
            subprocess.run(["pdftoppm","-f","1","-l","1","-singlefile","-scale-to","640","-png",str(source),str(first)],check=True)
            resize(first.with_suffix(".png"),path)


def sync(site,fixture_dir=None,dry_run=False):
    primary=read_blocks() if not fixture_dir else json.loads((fixture_dir/"zh.json").read_text())
    editions=sources(primary)
    ids={id:lang for lang,(id,_) in editions.items()}
    ids[ROOT]="zh"

    def build(lang):
        root,url=editions[lang]
        blocks=read_blocks(root) if not fixture_dir else json.loads((fixture_dir/(lang+".json")).read_text())
        return lang,compile_edition(blocks,root,url,lang,ids)

    with ThreadPoolExecutor(3) as pool:
        catalogs=dict(pool.map(build,editions))
    with tempfile.TemporaryDirectory(prefix="xmax-locales-",dir=site.parent) as temp:
        stage=Path(temp)
        removals=set()
        pending=[]
        for lang,catalog in catalogs.items():
            rel=Path("locales/catalogs",lang+".json")
            previous=json.loads((site/rel).read_text()) if (site/rel).is_file() else {"items":[]}
            prior={i["id"]:i for i in previous["items"]}
            olds={path for i in prior.values() if (path:=local_path(i))}
            news=set()
            for item in catalog["items"]:
                path=local_path(item)
                if path:
                    news.add(path)
                    old=prior.get(item["id"],{})
                    if old.get("original")!=item["original"] or not (site/path).is_file() or (path.endswith(".html") and old.get("title")!=item["title"]):
                        pending.append((item,stage,lang))
            removals.update(olds-news)
            (stage/rel).parent.mkdir(exist_ok=True,parents=True)
            (stage/rel).write_text(json.dumps(catalog,ensure_ascii=False,separators=(",",":"))+"\n","utf-8")
            index=stage/"locales/indexes"/(lang+".csv")
            index.parent.mkdir(exist_ok=True,parents=True)
            with index.open("w",newline="",encoding="utf-8-sig") as f:
                writer=csv.writer(f);writer.writerow(HEADERS[lang])
                for item in catalog["items"]:
                    if item["category"]=="article":writer.writerow([item.get("date",""),item["group"],item["title"],item["format"],item["source"]])
            print(lang,dict(Counter(i["category"] for i in catalog["items"])),flush=True)
        english_films = [item for item in catalogs["en"]["items"] if item["category"] == "video"]
        (stage/"locales/english-films.json").write_text(json.dumps(english_films,ensure_ascii=False,separators=(",",":"))+"\n","utf-8")
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(lambda job:make_preview(*job),pending))
        changed=0
        for file in stage.rglob("*"):
            if not file.is_file():continue
            target=site/file.relative_to(stage)
            if target.is_file() and target.read_bytes()==file.read_bytes():continue
            changed+=1
            if not dry_run:
                target.parent.mkdir(parents=True,exist_ok=True)
                os.replace(file,target)
        if not dry_run:
            for path in removals: (site/path).unlink(missing_ok=True)
        print(f"{len(catalogs)} editions, {len(pending)} rebuilt previews, {changed} updated files, {len(removals)} obsolete files.")
    return catalogs


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-dir",type=Path,default=Path("public"))
    parser.add_argument("--fixture-dir",type=Path)
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    sync(args.site_dir.resolve(),args.fixture_dir,args.dry_run)
