"""Select a 50k 'balanced' sample of XTRAINS and fetch only those images from the
remote 16 GB zip via HTTP range requests (no full download).

'Balanced' here means: for each of TypeA, TypeB, TypeC the sample holds >= 17 500 positives
and >= 17 500 negatives, so a balanced 25k-train / 10k-test set can be drawn per network,
exactly as the paper does. Seed 42. Resumable: already-downloaded files are skipped.
Outputs: data/sample50k/selected.csv, data/sample50k/images/<name>.png, data/sample50k/fetch.log
"""
import csv, io, os, random, struct, sys, time, zlib, zipfile, http.client, urllib.request, threading
from concurrent.futures import ThreadPoolExecutor, as_completed

URL="https://xtrains.di.fct.unl.pt/xtrains_dataset.zip"; HOST="xtrains.di.fct.unl.pt"; PATH="/xtrains_dataset.zip"
SIZE=16738105713; NEED=17_500; TOTAL=50_000; SEED=42; THREADS=24
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT=os.path.join(ROOT,'data','sample50k'); IMG=os.path.join(OUT,'images'); os.makedirs(IMG, exist_ok=True)
log=open(os.path.join(OUT,'fetch.log'),'a')
def say(*a):
    s=' '.join(str(x) for x in a); print(s, flush=True); log.write(s+'\n'); log.flush()

# ---------- 1. selection ----------
sel_path=os.path.join(OUT,'selected.csv')
import gzip
_lab=os.path.join(ROOT,'data','trains_full_labels.csv')
rows=list(csv.DictReader(gzip.open(_lab+'.gz','rt') if os.path.exists(_lab+'.gz') else open(_lab)))
if not os.path.exists(sel_path):
    rnd=random.Random(SEED)
    A=[r for r in rows if r['TypeA']=='1']; C=[r for r in rows if r['TypeC']=='1']
    chosen={}
    for r in rnd.sample(A, NEED): chosen[r['name']]=r
    for r in rnd.sample(C, NEED): chosen[r['name']]=r
    def cnt(t): 
        p=sum(1 for r in chosen.values() if r[t]=='1'); return p, len(chosen)-p
    rest=[r for r in rows if r['name'] not in chosen]; rnd.shuffle(rest)
    bp,bn=cnt('TypeB')
    for r in rest:
        if len(chosen)>=TOTAL: break
        if r['TypeB']=='1' and bp<NEED: chosen[r['name']]=r; bp+=1
        elif r['TypeB']=='0' and bn<NEED: chosen[r['name']]=r; bn+=1
    for r in rest:
        if len(chosen)>=TOTAL: break
        if r['name'] not in chosen: chosen[r['name']]=r
    sel=sorted(chosen.values(), key=lambda r:r['name'])
    with open(sel_path,'w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(sel)
    for t in ['TypeA','TypeB','TypeC']:
        p=sum(1 for r in sel if r[t]=='1'); say(f"selected {t}: pos={p} neg={len(sel)-p}")
    say("selected total:", len(sel))
sel=list(csv.DictReader(open(sel_path)))
names=[r['name'] for r in sel]

# ---------- 2. zip directory (remote) ----------
class RemoteFile(io.RawIOBase):
    def __init__(s): s.pos=0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s, off, whence=0):
        s.pos = off if whence==0 else (s.pos+off if whence==1 else SIZE+off); return s.pos
    def readinto(s, b):
        k=min(len(b), SIZE-s.pos)
        if k<=0: return 0
        d=urllib.request.urlopen(urllib.request.Request(URL, headers={'Range': f'bytes={s.pos}-{s.pos+k-1}'}), timeout=300).read()
        b[:len(d)]=d; s.pos+=len(d); return len(d)
say("reading remote zip directory ...")
z=zipfile.ZipFile(io.BufferedReader(RemoteFile(), buffer_size=16*1024*1024))
infos={zi.filename: zi for zi in z.infolist()}
todo=[]
for n in names:
    dst=os.path.join(IMG, n+'.png')
    if os.path.exists(dst) and os.path.getsize(dst)>0: continue
    todo.append((n, infos[f'xtrains_dataset/images/{n}.png']))
say(f"to fetch: {len(todo)} of {len(names)} (rest already present)")

# ---------- 3. parallel range fetch ----------
local=threading.local()
def conn():
    c=getattr(local,'c',None)
    if c is None: c=http.client.HTTPSConnection(HOST, timeout=120); local.c=c
    return c
def fetch(n, zi):
    dst=os.path.join(IMG, n+'.png')
    # local header (30 bytes) + name + extra + compressed data; extra len must be read from local header
    start=zi.header_offset; end=start+30+len(zi.filename.encode())+64+zi.compress_size+64  # generous
    for attempt in range(6):
        try:
            c=conn(); c.request('GET', PATH, headers={'Range': f'bytes={start}-{end}'}); r=c.getresponse(); raw=r.read()
            if r.status not in (200,206): raise IOError(f"status {r.status}")
            sig,ver,flag,comp,_,_,crc,csize,usize,nlen,elen=struct.unpack('<IHHHHHIIIHH', raw[:30])
            if sig!=0x04034b50: raise IOError("bad local header")
            data=raw[30+nlen+elen:30+nlen+elen+zi.compress_size]
            if len(data)!=zi.compress_size: raise IOError("short read")
            if zi.compress_type==zipfile.ZIP_DEFLATED: data=zlib.decompress(data, -15)
            elif zi.compress_type!=zipfile.ZIP_STORED: raise IOError("unsupported compression")
            if (zlib.crc32(data)&0xffffffff)!=zi.CRC: raise IOError("crc mismatch")
            with open(dst+'.part','wb') as f: f.write(data)
            os.replace(dst+'.part', dst); return True
        except Exception as e:
            local.c=None; time.sleep(1.5*(attempt+1)); err=e
    say("FAILED", n, err); return False
t0=time.time(); done=0; fail=0
with ThreadPoolExecutor(THREADS) as ex:
    futs=[ex.submit(fetch, n, zi) for n,zi in todo]
    for f in as_completed(futs):
        done+=1; fail+= (not f.result())
        if done%1000==0 or done==len(todo):
            el=time.time()-t0; say(f"{done}/{len(todo)} files, {fail} failed, {el/60:.1f} min elapsed, ETA {(len(todo)-done)*el/done/60:.1f} min")
say("DONE. present:", sum(1 for n in names if os.path.exists(os.path.join(IMG,n+'.png'))), "of", len(names))
