"""Fetch 30 s clips (from 40 % in) for manifest.csv as 48 kHz mono Opus. Resumable: clips.csv is append-only."""
import csv,io,os,re,subprocess,sys,threading,zipfile,collections,concurrent.futures as cf,requests,pandas as pd
TARGET=int(os.environ.get('TARGET',500)); ARTIST_CAP=10; UA='genre-research/0.1'
os.makedirs('clips',exist_ok=True); L=threading.Lock(); tl=threading.local()
def S():
    if not hasattr(tl,'s'): tl.s=requests.Session(); tl.s.headers['User-Agent']=UA
    return tl.s
class Remote(io.RawIOBase):
    def __init__(s,u): s.u=u; s.n=int(requests.head(u,timeout=60).headers['Content-Length']); s.p=0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p=o if w==0 else (s.p+o if w==1 else s.n+o); return s.p
    def readinto(s,b):
        if s.p>=s.n: return 0
        e=min(s.p+len(b),s.n)-1; r=S().get(s.u,headers={'Range':f'bytes={s.p}-{e}'},timeout=120); r.raise_for_status()
        b[:len(r.content)]=r.content; s.p+=len(r.content); return len(r.content)
FMA='https://os.unil.cloud.switch.ch/fma/fma_large.zip'
idx={}
def fma_index():
    z=zipfile.ZipFile(io.BufferedReader(Remote(FMA),8<<20))
    for i in z.infolist():
        m=re.search(r'/(\d{6})\.mp3$',i.filename)
        if m: idx[str(int(m[1]))]=(i.header_offset,i.compress_size,i.compress_type)
def enc(inp,out,ss=None,data=None):
    c=['ffmpeg','-v','error','-nostdin' if data is None else '-hide_banner','-y']
    if data is None: c+=['-user_agent',UA,'-rw_timeout','60000000']
    if ss: c+=['-ss',f'{ss:.1f}']
    c+=(['-f','mp3'] if data is not None else [])+['-threads','1','-i',inp,'-t','30','-vn','-map_metadata','-1','-ac','1','-ar','48000','-c:a','libopus','-b:a','96k',out]
    p=subprocess.run(c,input=data,capture_output=True,timeout=240)
    if p.returncode or not os.path.exists(out) or os.path.getsize(out)<150_000:
        if os.path.exists(out): os.remove(out)
        return False
    return True
def secs(x):
    try:
        x=str(x); return sum(float(v)*60**k for k,v in enumerate(reversed(x.split(':'))))
    except ValueError: return 0
have=collections.Counter(); per=collections.Counter(); done=set()
if os.path.exists('clips.csv'):
    for r in csv.DictReader(open('clips.csv')): have[r['genre']]+=1; per[r['genre'],r['artist']]+=1; done.add((r['source'],r['id']))
else: open('clips.csv','w').write('file,source,id,genre,artist,licence,title\n')
def add(f,row,title):
    with L:
        csv.writer(open('clips.csv','a')).writerow([f,row.source,row.id,row.genre,row.artist,row.licence,title]); have[row.genre]+=1; per[row.genre,row.artist]+=1
def full(row):
    with L: return have[row.genre]>=TARGET or per[row.genre,row.artist]>=ARTIST_CAP
def one(row):
    if full(row) or (row.source,row.id) in done: return
    try:
        if row.source=='fma':
            if row.id not in idx: return
            o,n,ct=idx[row.id]; r=S().get(FMA,headers={'Range':f'bytes={o}-{o+n+400}'},timeout=120); r.raise_for_status(); b=r.content
            st=30+int.from_bytes(b[26:28],'little')+int.from_bytes(b[28:30],'little'); b=b[st:st+n]
            if ct==8:
                import zlib; b=zlib.decompress(b,-15)
            elif ct==12:
                import bz2; b=bz2.decompress(b)
            elif ct: raise ValueError(f'zip compression {ct}')
            f=f'clips/fma_{row.id}.opus'
            if enc('pipe:0',f,data=b): add(f,row,'')
        elif row.source=='jam':
            f=f'clips/jam_{row.id}.opus'
            if enc(f'https://prod-1.storage.jamendo.com/?trackid={row.id}&format=mp31',f,ss=75): add(f,row,'')
        else:
            r=S().get(f'https://archive.org/metadata/{row.id}',timeout=60); r.raise_for_status(); d=r.json()
            fs=[x for x in d.get('files',[]) if x['name'].lower().endswith('.mp3') and 90<secs(x.get('length',0))<900]
            best={}
            for x in fs:
                k=re.sub(r'(_64kb|_vbr)?\.mp3$','',x['name'],flags=re.I)
                if k not in best or '_64kb' in best[k]['name']: best[k]=x
            fs=list(best.values()); k=8 if thin[row.genre] else 2
            step=max(1,len(fs)/k); fs=[fs[int(i*step)] for i in range(min(k,len(fs)))]
            for j,x in enumerate(fs):
                if full(row): return
                f=f'clips/ia_{re.sub(r"[^A-Za-z0-9._-]","_",row.id)}_{j}.opus'
                # one range request at the average bitrate; the MP3 decoder resyncs on the next frame
                n=int(x['size']); o=int(n*.4); k31=int(n/secs(x['length'])*33)
                r=S().get(f'https://archive.org/download/{row.id}/{requests.utils.quote(x["name"])}',headers={'Range':f'bytes={o}-{o+k31}'},timeout=90)
                if r.status_code!=206: continue
                if enc('pipe:0',f,data=r.content): add(f,row,x.get('title') or x['name'])
    except Exception as e: print('ERR',row.source,row.id,type(e).__name__,str(e)[:100],flush=True)
m=pd.read_csv('manifest.csv',dtype=str,keep_default_na=False); c=m.groupby('genre').size(); thin={g:n<260 for g,n in c.items()}
if len(sys.argv)>1: m=m.groupby('source').head(int(sys.argv[1]))
# GENRE=Techno TARGET=1200: top up one genre from netlabels only
if os.environ.get('GENRE'): m=m[(m.genre==os.environ['GENRE'])&(m.source=='ia')]
if (m.source=='fma').any(): print('indexing fma',flush=True); fma_index(); print(len(idx),flush=True)
def run(src,w):
    with cf.ThreadPoolExecutor(w) as ex:
        for n,_ in enumerate(ex.map(one,list(m[m.source==src].itertuples(index=False)))):
            if n%200==0: print(src,n,sum(have.values()),flush=True)
ts=[threading.Thread(target=run,args=a) for a in (('ia',8),('jam',2),('fma',2))]
[t.start() for t in ts]; [t.join() for t in ts]
print('DONE',dict(have),flush=True)
