"""Stream a Discogs releases dump (CC0) and keep electronic releases: id, artists, title, labels+catnos, styles, track titles.
usage: discogs_dump.py releases.xml.gz out.jsonl"""
import sys,gzip,json,xml.etree.ElementTree as ET
n=k=0
with gzip.open(sys.argv[1]) as f, open(sys.argv[2],'w') as o:
    it=ET.iterparse(f,events=('start','end')); _,root=next(it)
    for ev,el in it:
        if ev!='end' or el.tag!='release': continue
        n+=1
        if any(g.text=='Electronic' for g in el.iterfind('genres/genre')):
            k+=1; o.write(json.dumps({'id':int(el.get('id')),'artists':[a.findtext('name') for a in el.iterfind('artists/artist')],'title':el.findtext('title'),
                'labels':[[l.get('name'),l.get('catno')] for l in el.iterfind('labels/label')],'styles':[s.text for s in el.iterfind('styles/style')],
                'genres':[g.text for g in el.iterfind('genres/genre')],'year':el.findtext('released'),'tracks':[t.findtext('title') for t in el.iterfind('tracklist/track')]},ensure_ascii=False)+'\n')
        root.clear()   # drop finished releases, or memory grows with the dump
        if n%1000000==0: print(n,k,flush=True)
print('DONE',n,'releases,',k,'electronic')
