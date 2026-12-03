"""Mirror publicly downloadable files explicitly listed by the published Notion kits."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / 'sources.json').read_text())
DRIVE_IDS = list(dict.fromkeys(row['driveId'] for row in SOURCES))
TAG = 'xmax-official-media-2026-12-v1'
REPO = 'evanpanan/XBelievers'
ASSETS = f'https://github.com/{REPO}/releases/download/{TAG}/'
BRIDGE = 'G0Cxq0X5mvE'
MAX_BYTES = 1_980_000_000


def run(args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def gh(*args, **kwargs):
    return run(['gh', 'release', *args, '--repo', REPO], **kwargs)


def ensure_release():
    if subprocess.run(['gh','release','view',TAG,'--repo',REPO], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
        gh('create',TAG,'--target',os.environ['GITHUB_SHA'],'--latest=false','--title','XMAX official films · December 2026','--notes','Video editions linked from the public XMAX resource kits. Original formats and language editions are recorded in films.json.')


def assets():
    result=gh('view',TAG,'--json','assets',capture_output=True,text=True)
    return {a['name']:a for a in json.loads(result.stdout)['assets']}


def probe(path):
    out=run(['ffprobe','-v','error','-of','json','-show_streams','-show_format',str(path)],capture_output=True,text=True)
    info=json.loads(out.stdout)
    v=next(s for s in info['streams'] if s['codec_type']=='video' and s['disposition'].get('attached_pic')==0)
    a=next(s for s in info['streams'] if s['codec_type']=='audio')
    duration=float(info['format']['duration'])
    if not 1<duration<24*60*60 or v['width']<240:
        raise ValueError('Invalid media duration or dimensions')
    return v,a,duration


def download(drive_id,destination):
    # gdown handles the same public confirmation form as the browser when a large
    # Drive file cannot be virus-scanned. No login, private cookies or credentials.
    import gdown
    filename=gdown.download(id=drive_id,output=str(destination),quiet=True,use_cookies=False)
    if not filename or not destination.is_file():
        raise ValueError('Drive did not provide the public download')


def convert(src,dst):
    v,a,seconds=probe(src)
    size=src.stat().st_size
    org_video=v['codec_name']=='h264' and v.get('pix_fmt') in ('yuv420p','yuvj420p')
    args=['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(src),'-map','0:v:0','-map','0:a:0']
    if org_video and size<MAX_BYTES-10_000_000:
        args+=['-c:v','copy']
    else:
        bitrate=min(math.floor((MAX_BYTES-32_000_000)*8/seconds)-192_000,int(v.get('bit_rate') or 18_000_000))
        args+=['-c:v','libx264','-preset','fast','-pix_fmt','yuv420p','-b:v',str(bitrate),'-maxrate',str(bitrate),'-bufsize',str(bitrate*2)]
    args+=['-c:a','copy'] if a['codec_name']=='aac' else ['-c:a','aac','-b:a','160k']
    run(args+['-movflags','+faststart',str(dst)])
    final_video,_,playtime=probe(dst)
    assert (final_video['width'],final_video['height'])==(v['width'],v['height'])
    assert abs(playtime-seconds)<3 and 0<dst.stat().st_size<MAX_BYTES
    with dst.open('rb') as f:
        assert b'moov' in f.read(1024), 'Fast-start header was not present'
    return dict(width=v['width'],height=v['height'],duration=round(playtime,3),sourceBytes=size,
        bytes=dst.stat().st_size,sourceVideo=v['codec_name'],audioCodec='aac',sourceAudioLanguage=a.get('tags',{}).get('language','und'),
        quality='4K' if v['height']>=2160 else f"{v['height']}p",mimeType='video/mp4')


def batch(shard):
    known=assets()
    failures=[]
    for drive_id in DRIVE_IDS[shard::4]:
        row=next(r for r in SOURCES if r['driveId']==drive_id)
        basename=f"{row['locale']}-{row['youtubeId']}"
        if basename+'.json' in known and basename+'.mp4' in known:
            print(f'Already published: {basename}',flush=True)
            continue
        try:
            with tempfile.TemporaryDirectory() as tmp:
                d=Path(tmp);src=d/'original';dst=d/(basename+'.mp4')
                print('Obtaining the public file for '+basename,flush=True)
                download(drive_id,src)
                info=convert(src,dst)
                info.update(driveId=drive_id,src=ASSETS+quote(dst.name))
                sidecar=dst.with_suffix('.json');sidecar.write_text(json.dumps(info))
                gh('upload',TAG,str(dst),'--clobber')
                gh('upload',TAG,str(sidecar),'--clobber')
                print(f"Published {basename}, {info['width']}x{info['height']}, {info['bytes']} bytes",flush=True)
        except Exception as error:
            # Do not print signed download URLs if the provider returns a refusal.
            print(f"::warning::{basename} failed: {type(error).__name__}: {str(error)[:320]}",flush=True)
            failures.append(basename)
    if failures:
        raise SystemExit('Unpublished: '+', '.join(failures))


def assemble():
    known=assets()
    by_drive={}
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        for drive_id in DRIVE_IDS:
            row=next(r for r in SOURCES if r['driveId']==drive_id)
            base=f"{row['locale']}-{row['youtubeId']}"
            if base+'.mp4' not in known or base+'.json' not in known:continue
            gh('download',TAG,'-p',base+'.json','-D',str(d))
            info=json.loads((d/(base+'.json')).read_text())
            if info['driveId']==drive_id and known[base+'.mp4']['size']==info['bytes']:
                by_drive[drive_id]=info
        items={}
        missing=[]
        for row in SOURCES:
            key=row['key']
            if key=='zh:'+BRIDGE:
                items[key]=dict(manifest='/assets/bridge-4k/index.m3u8',mimeType='application/vnd.apple.mpegurl',width=3840,height=2160,quality='4K',audio='zh',driveId=row['driveId'],title=row['title'])
                continue
            info=by_drive.get(row['driveId'])
            if not info or (key=='en:'+BRIDGE and not 357<info['duration']<361):
                missing.append(key)
                continue
            items[key]={**{f:info[f] for f in ('src','width','height','duration','bytes','quality','mimeType','driveId')},'title':row['title'],'edition':row['locale']}
        manifest=d/'films.json';manifest.write_text(json.dumps(items,ensure_ascii=False,indent=2)+'\n')
        gh('upload',TAG,str(manifest),'--clobber')
        print('Published locale versions:',len(items),'Missing:',missing,flush=True)
        if missing:
            print('::warning::Missing editions: '+', '.join(missing))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','batch','assemble']);parser.add_argument('shard',type=int,nargs='?')
    args=parser.parse_args()
    if args.command=='prepare':ensure_release()
    elif args.command=='batch':batch(args.shard)
    else:assemble()
