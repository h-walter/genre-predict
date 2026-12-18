import requests
S=requests.Session(); S.headers['User-Agent']='genre-research/0.1'
tags=['house','deep house','tech house','progressive house','acid house','minimal','minimal techno','techno','hard techno','dub techno','detroit techno','acid techno','schranz','acid','trance','psytrance','goa','hard trance','progressive trance','uk garage','2-step','garage','speed garage','bassline','future garage','electro','breaks','breakbeat','drum and bass','drum & bass','dnb','jungle','dubstep','hardcore','gabber','speedcore','breakcore','footwork','juke','disco','nu disco','italo disco','idm','downtempo','ambient','dub','hip hop','trip hop','grime','hardstyle','afro house','ebm','industrial']
def n(q):
    r=S.get('https://archive.org/advancedsearch.php',params={'q':q,'rows':0,'output':'json','fl[]':'identifier'},timeout=60); r.raise_for_status(); return r.json()['response']['numFound']
print('all netlabels',n('collection:netlabels AND mediatype:audio'),'with cc licence',n('collection:netlabels AND mediatype:audio AND licenseurl:*creativecommons*'))
for t in tags:
    try: print(f'{t:20}',n(f'collection:netlabels AND mediatype:audio AND subject:"{t}"'))
    except Exception as e: print(t,'ERR',e)
