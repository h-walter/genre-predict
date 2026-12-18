"""Match archive.org netlabel releases to Discogs releases by catalogue number, confirmed by artist, label or a track title.
usage: discogs_match.py electronic.jsonl out.csv   (reads ia/catalogue.jsonl and clips.csv)"""
import sys,re,json,collections,pandas as pd
norm=lambda s:re.sub(r'[^a-z0-9]','',(s or '').lower())
def catnos(ident):
    # 'inoquo063', 'CFM057', 'siro304Glasscarpenter-...', 'nuke022-hanzzo-...' -> letters+digits prefixes
    out={norm(m) for m in re.findall(r'[A-Za-z]{2,}[-_ ]?\d{2,4}',ident)}
    return {c for c in out if len(c)>=4}
cat={}
for l in open('ia/catalogue.jsonl'):
    d=json.loads(l); c=d.get('creator'); c=' '.join(c) if isinstance(c,list) else (c or '')
    cat[d['identifier']]={'creator':norm(c),'labels':{norm(x) for x in d.get('collection',[]) if x not in('netlabels',) and not x.startswith('fav-')}}
clips=pd.read_csv('clips.csv',dtype=str,keep_default_na=False); ia=clips[clips.source=='ia']
titles=ia.groupby('id').title.apply(lambda s:{norm(re.sub(r'\.mp3$','',t,flags=re.I)) for t in s if t})
want={}   # catno -> ia identifiers
# ALL=1: every Creative Commons netlabel release in the catalogue, not only fetched ones
import os
for i in (cat if os.environ.get('ALL') else ia.id.unique()):
    for c in catnos(i): want.setdefault(c,set()).add(i)
print(len(ia.id.unique()),'releases,',sum(1 for i in ia.id.unique() if catnos(i)),'with a catalogue number in the identifier',flush=True)
hits=collections.defaultdict(list)
for l in open(sys.argv[1]):
    d=json.loads(l)
    for lab,cn in d['labels']:
        for i in want.get(norm(cn),()):
            a=cat.get(i,{}); dart={norm(x) for x in d['artists']}; dtr={norm(t) for t in d['tracks'] if t}
            why=[w for w,ok in(('artist',a.get('creator') and any(x and (x in a['creator'] or a['creator'] in x) for x in dart)),
                              ('label',any(x and (x in norm(lab) or norm(lab) in x) for x in a.get('labels',()))),
                              ('track',bool(dtr&titles.get(i,set())))) if ok]
            if why: hits[i].append((d['id'],d['styles'],'+'.join(why)))
# keep only strong matches: a track title agrees, or both artist and label do; best first
strong=lambda w:'track' in w or ('artist' in w and 'label' in w)
rows=[]
for i,h in hits.items():
    h=sorted([x for x in h if strong(x[2])],key=lambda x:-len(x[2]))
    if h: rows.append((i,h[0][0],'|'.join(h[0][1]),h[0][2],len(h)))
pd.DataFrame(rows,columns='ia_id discogs_id styles why n'.split()).to_csv(sys.argv[2],index=False)
print('matched',len(rows),'releases;',collections.Counter(r[3] for r in rows).most_common(6))
