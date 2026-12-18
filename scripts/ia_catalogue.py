"""Fetch identifier/subject/creator/licence for every Creative Commons netlabel release."""
import requests,json,sys,time
S=requests.Session(); S.headers['User-Agent']='genre-research/0.1'
p={'q':'collection:netlabels AND mediatype:audio AND licenseurl:*creativecommons*','fields':'identifier,subject,creator,licenseurl,collection,date','count':5000}
n=0
with open(sys.argv[1],'w') as f:
    while True:
        for k in range(6):
            r=S.get('https://archive.org/services/search/v1/scrape',params=p,timeout=180)
            if r.ok: break
            time.sleep(5*2**k)
        r.raise_for_status(); d=r.json()
        for i in d['items']: f.write(json.dumps(i)+'\n')
        n+=len(d['items']); print(n,'/',d.get('total'),flush=True)
        if not d.get('cursor'): break
        p['cursor']=d['cursor']
