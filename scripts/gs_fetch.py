"""GiantSteps (Beatport) clips as a TEST-ONLY set: checksum, then the same 48 kHz mono Opus as training."""
import os,glob,hashlib,subprocess,csv,requests,concurrent.futures as cf
os.makedirs('gs/clips',exist_ok=True); J={}
for d in('tempo','key'):
    r=f'gs/giantsteps-{d}-dataset'
    for f in glob.glob(r+'/annotations/genre/*.genre'):
        i=os.path.basename(f)[:-6]; J[i]=(open(f).read().strip().replace(' ','-').replace('hardcore-hard-techno','hardcore-hard-techno'),r)
def one(i):
    g,r=J[i]; o=f'gs/clips/{i.split(".")[0]}.opus'
    if not os.path.exists(o):
        try: b=requests.get(f'https://www.cp.jku.at/datasets/giantsteps/backup/{i}.mp3',timeout=90).content
        except Exception as e: return i,g,o,type(e).__name__
        m=glob.glob(f'{r}/md5/{i}*'); want=open(m[0]).read().split()[0] if m else ''
        if hashlib.md5(b).hexdigest()!=want: return i,g,o,'bad checksum'
        subprocess.run(['ffmpeg','-v','error','-y','-f','mp3','-i','pipe:0','-ac','1','-ar','48000','-c:a','libopus','-b:a','96k',o],input=b)
    return i,g,o,'ok' if os.path.exists(o) and os.path.getsize(o)>600000 else 'short'
import collections
with cf.ThreadPoolExecutor(6) as ex: R=list(ex.map(one,J))
print(collections.Counter(r[3] for r in R))
with open('gs/clips.csv','w') as f:
    w=csv.writer(f); w.writerow(['file','genre']); [w.writerow([o,g]) for i,g,o,s in R if s=='ok']
