"""Offline genre lookup: a track's artist + title against the Discogs dump (electronic.jsonl). Nothing leaves the machine.
usage: discogs_lookup.py tracks.csv electronic.jsonl out.csv   (tracks.csv: file, genre[, artist, title]; tags read if missing)"""
import sys,re,json,subprocess,collections,concurrent.futures as cf,pandas as pd
N=lambda s:re.sub(r'[^a-z0-9]','',re.sub(r'\(.*?\)|\[.*?\]|feat\..*','',(s or '').lower()))   # drop "(Original Mix)", "[label]", "feat. x"
t=pd.read_csv(sys.argv[1],dtype=str,keep_default_na=False)
def tags(f):
    j=json.loads(subprocess.run(['ffprobe','-v','error','-show_entries','format_tags','-of','json',f],capture_output=True,text=True).stdout or '{}').get('format',{}).get('tags',{})
    j={k.lower():v for k,v in j.items()}; return j.get('artist',''),j.get('title','')
with cf.ThreadPoolExecutor(8) as ex: at=list(ex.map(tags,t.file))
t['a']=[N(a) for a,_ in at]; t['ti']=[N(x) for _,x in at]
want=collections.defaultdict(list)
for k,(a,ti) in enumerate(zip(t.a,t.ti)):
    if a and ti: want[ti].append(k)
hits=collections.defaultdict(list)
for l in open(sys.argv[2]):
    d=json.loads(l)
    for tr in d['tracks']:
        for k in want.get(N(tr),()):
            if any(N(x)==t.a[k] or (t.a[k] and N(x) and (t.a[k] in N(x) or N(x) in t.a[k])) for x in d['artists']) or t.a[k] in N(d['title']): hits[k].append(d['styles'])
# a track's styles: those on most of its matching releases
t['styles']=['|'.join(s for s,c in collections.Counter(x for h in hits.get(k,[]) for x in set(h)).items() if c*2>=len(hits[k])) if k in hits else '' for k in range(len(t))]
t.drop(columns=['a','ti']).to_csv(sys.argv[3],index=False); print('found',sum(1 for k in range(len(t)) if k in hits),'of',len(t))
