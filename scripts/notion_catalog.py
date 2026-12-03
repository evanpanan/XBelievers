"""Map the published block tree to the same categories and links consumed by the site."""
import re
from pathlib import PurePosixPath
from urllib.parse import parse_qs, quote, urlencode, urlsplit

ROOT = "26fb24b6-97c3-817f-8642-c51edb0b3c13"
ROOT_URL = "https://app.notion.com/p/XMAX-Nasdaq-XMAX-" + ROOT.replace("-", "")
DOC_LIMIT = 24 * 1024 ** 2


def value(block, key="title"):
    return "".join(part[0] for part in block.get("properties", {}).get(key, [])).strip()


def valid_url(url):
    return bool(isinstance(url, str) and urlsplit(url).scheme in {"http", "https"} and urlsplit(url).hostname)


def links(block):
    result = []
    for part in block.get("properties", {}).get("title", []):
        for mark in part[1] if len(part) > 1 else []:
            if len(mark) > 1 and mark[0] == "a" and valid_url(mark[1]):
                result.append((part[0].strip(), mark[1].strip()))
    if not result:
        result.extend((url, url) for url in re.findall(r'https?://[^\s<>【】]+', value(block)) if valid_url(url))
    return result


def byte_size(text):
    match = re.fullmatch(r"([\d.]+)\s*(B|KiB|MiB|GiB|KB|MB|GB)", text, re.I)
    if not match:
        return 0
    units = {"b":1,"kib":1024,"mib":1024**2,"gib":1024**3,"kb":1000,"mb":1000**2,"gb":1000**3}
    return float(match[1]) * units[match[2].lower()]


def youtube_id(url):
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if host == "youtu.be":
        candidate = parts.path.strip("/").split("/")[0]
    elif host in {"www.youtube.com","youtube.com","m.youtube.com","www.youtube-nocookie.com"}:
        candidate = parse_qs(parts.query).get("v", [""])[0] or parts.path.strip("/").split("/")[-1]
    else:
        return ""
    return candidate if re.fullmatch(r"[\w-]{11}", candidate) else ""


def english_original(block):
    # Editors can link the original English upload in a localized video's Notion caption.
    caption = block.get("properties", {}).get("caption", [])
    urls = links({"properties": {"title": caption}})
    own = youtube_id(value(block, "source"))
    originals = {video for _, url in urls if (video := youtube_id(url)) and video != own}
    return originals.pop() if len(originals) == 1 else None


def attachment_url(block):
    source = value(block, "source")
    if valid_url(source):
        return source
    if not source.startswith("attachment:"):
        raise ValueError(f"Missing attachment source on {block['id']}")
    query = urlencode(dict(table="block",id=block["id"],spaceId=block["space_id"],cache="v2"))
    return "https://app.notion.com/signed/" + quote(source,safe="") + "?" + query


def compile_catalog(blocks, previous):
    items, navigation = [], []
    old_items = {item["id"]:item for item in previous.get("items",[])}

    def children(block):
        return [blocks[key] for key in block.get("content", [])]

    def add(block, category, title, **extra):
        item = dict(id=block["id"],category=category,title=title,format="",source=ROOT_URL+"#"+block["id"].replace("-",""),download="",preview="",thumb="",group="",description="",blockId=block["id"])
        item.update(extra)
        items.append(item)
        return item

    def file(block, parents):
        name = value(block) or value(block, "source").split(":")[-1]
        ext = PurePosixPath(name).suffix.lower().lstrip(".")
        if not re.fullmatch(r"[a-z0-9]{1,10}",ext):
            ext = "bin"
        key = block["id"]
        url = attachment_url(block)
        in_guide = any("教程" in label or "指南" in label for label in parents)
        is_image = block["type"] == "image"
        category = "poster" if is_image else ("guide" if in_guide else "document")
        group = parents[-1] if parents else ""
        title = PurePosixPath(name).stem.strip(" _")
        if is_image and re.fullmatch(r"[\d().]+",title):
            title = "海报 " + title
        if category == "document":
            if "公告披露" in group:
                match = re.fullmatch(r"([^_]+)_XMAX_(\d{4})(\d{2})(\d{2})_(.+?)_CN",title)
                if match:
                    form,y,m,d,subject = match.groups()
                    title = f'{form} · {subject.replace("_"," ")}（{y}.{m}.{d}）'
                group = "公告披露"
            elif len(parents) >= 2 and len(children(blocks[block["parent_id"]])) == 1 and parents[0].startswith("资料"):
                group = "公司资料"
        local = not is_image and byte_size(value(block,"size")) <= DOC_LIMIT
        path = f"docs/{key}.{ext}"
        download = path if local else (url + "&download=true" if url.startswith("https://app.notion.com/signed/") else url)
        preview = f"previews/{key}.html" if local and ext=="xlsx" else (path if local else url)
        thumbnail = f"thumbs/{key}.webp" if is_image or ext=="pdf" else ""
        return add(block,category,title,format=ext.upper(),download=download,preview=preview,thumb=thumbnail,group=group,original=url,fileName=name,size=value(block,"size"))

    def articles(blocks_in_group,group):
        pending=[]
        for block in blocks_in_group:
            if block.get("content"):
                if pending:
                    raise ValueError(f"Unmatched article title before nested group: {pending[-1]}")
                articles(children(block),value(block) or group)
                continue
            if block["type"] in {"file","image","pdf"}:
                file(block,["文章",group])
                continue
            rows = links(block)
            url = value(block,"link") or value(block,"source")
            if not rows and valid_url(url):
                rows=[(value(block),url)]
            label = re.sub(r"https?://\S+","",value(block)).strip()
            if label: pending.append(label)
            if not rows: continue
            heading = "".join(pending).strip()
            pending.clear()
            date = ""
            match = re.match(r"^【([^】]+)】\s*(.*)",heading,re.S)
            if match: date,heading = match.groups()
            for idx,(label,url) in enumerate(rows):
                host = urlsplit(url).hostname
                if host=="mp.weixin.qq.com" and urlsplit(url).path.startswith("/s/"):
                    url=url.split("?",1)[0]
                platform = "微信" if host=="mp.weixin.qq.com" else "X" if host in {"x.com","twitter.com","www.x.com"} else host
                account = urlsplit(url).path.strip("/").split("/")[0]
                fallback = f"@{account} 的 X 帖文" if platform=="X" else url
                title = (heading if len(rows)==1 else label).strip() or fallback
                desc = "微信公众平台原文" if platform=="微信" else platform+" 原文"
                item=add(block,"article",title,source=url,format=platform,group=group,date=date,description=desc)
                if idx: item["id"] += f"-{idx+1}"
        # Section notes and headings with no attached link have no standalone reader.

    def visit(block, parents, siblings):
        kind = block["type"]
        label = value(block).lstrip("🔵").strip()
        if kind in {"file","image","pdf"}:
            file(block,parents)
        elif kind=="video":
            src = value(block,"source")
            yt = youtube_id(src)
            if not valid_url(src):
                src = attachment_url(block)
            downloads = [url for other in siblings if other["type"]=="text" for _,url in links(other)]
            direct = downloads[0] if downloads else ""
            item=add(block,"video",label or (parents[-1] if parents else "影片"),format="YouTube" if yt else "视频",source=src,download=direct,preview="https://www.youtube-nocookie.com/embed/"+yt if yt else src,thumb=f"thumbs/{block['id']}.webp" if yt else "",group="品牌影片" if len(parents)<=2 else parents[-2])
            if original := english_original(block): item["englishVideoId"] = original
            if direct: item["downloadProvider"]="Google Drive" if urlsplit(direct).hostname=="drive.google.com" else "原片"
            old = old_items.get(item["id"],{})
            if old.get("nativeVideo") and yt and youtube_id(old.get("source",""))==yt:
                for key in ("nativeVideo","poster","fileName","format","size","download"):
                    if key in old:item[key]=old[key]
                item.pop("downloadProvider",None)
                item["originalDownload"]=direct
        elif block.get("content"):
            members=children(block)
            path=parents+[label] if label else parents
            article_group = any("文章" in a for a in path)
            text_group = any(links(b) for b in members) and all(b["type"] in {"text","header","sub_header","sub_sub_header","bookmark","bulleted_list","numbered_list"} for b in members)
            if article_group or text_group:
                articles(members,label)
            else:
                for child in members:
                    visit(child,path,members)
        elif kind in {"bookmark","embed","text"} and not any(s["type"]=="video" for s in siblings):
            href=value(block,"link") or value(block,"source")
            if valid_url(href): navigation.append(dict(title=label or urlsplit(href).hostname,url=href,group="相关入口"))
            for title,url in links(block):
                navigation.append(dict(title=title or urlsplit(url).hostname,url=url,group="其他语言版本" if "语言" in label else (parents[-1] if parents else "相关入口")))

    members=children(blocks[ROOT])
    for child in members: visit(child,[],members)
    if not items or len(items)!=len({i["id"] for i in items}):
        raise ValueError("Invalid catalog: empty or duplicate entries")
    catalog = {"items":items,"links":navigation}
    # The source edit time stays stable between polls, including when the runner restarts.
    edited = max((block.get("last_edited_time", 0) for block in blocks.values()), default=0)
    if edited:
        catalog["sourceUpdatedAt"] = edited
    return catalog
