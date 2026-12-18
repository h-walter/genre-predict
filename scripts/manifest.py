"""One balanced list of sources: (source, id, genre, artist group). IA rows are releases; FMA/Jamendo rows are tracks."""
import sys,json,ast,random,collections,re,pandas as pd
sys.path.insert(0,'scripts'); from labels import genre
random.seed(7); rows=[]
def art(s,fallback):
    s=re.sub(r'\W+',' ',str(s or '').lower()).strip()
    return s if s and not re.search(r'\bvarious\b|^va$|^v a$|^none$',s) else fallback
for l in open('ia/catalogue.jsonl'):
    d=json.loads(l); g=genre(d.get('subject')); c=d.get('creator'); c=' '.join(c) if isinstance(c,list) else c
    if g and g not in('Footwork','Progressive House'): rows.append(('ia',d['identifier'],g,art(c,d['identifier']),d['licenseurl']))
F={'Rock':'Rock','Pop':'Pop','Jazz':'Jazz','Classical':'Classical','Folk':'Folk','Country':'Folk','Soul-RnB':'Soul / Funk','Funk':'Soul / Funk','Blues':'Blues','Disco':'Disco','Techno':'Techno','House':'House','Drum & Bass':'Drum & Bass','Jungle':'Drum & Bass','Dubstep':'Dubstep','Hip-Hop':'Hip Hop','Reggae - Dub':'Dub / Reggae'}
ELECTRONIC={'Techno','House','Drum & Bass','Dubstep','Disco'}
gt=pd.read_csv('fma/fma_metadata/genres.csv',index_col=0)
t=pd.read_csv('fma/fma_metadata/tracks.csv',index_col=0,header=[0,1],low_memory=False)
bad=set('Experimental,Noise,Ambient Electronic,IDM,Glitch,Trip-Hop,Dance,Breakbeat,Breakcore - Hard,Spoken,International,Chip Music,Downtempo'.split(','))
for i,gs,a,lic in zip(t.index,t['track','genres'],t['artist','name'],t['track','license']):
    names=[gt.title[x] for x in ast.literal_eval(gs)]; tops={gt.title[gt.top_level[x]] for x in ast.literal_eval(gs)}
    m={F[n] for n in names if n in F}
    if len(m)!=1 or bad&set(names): continue
    g=m.pop()
    if g not in ELECTRONIC|{'Dub / Reggae'} and len(tops)>1: continue
    if g in ELECTRONIC-{'Disco'} and tops!={'Electronic'}: continue
    rows.append(('fma',str(i),g,art(a,f'fma{i}'),lic))
J={'trance':'Trance','deephouse':'Deep House','drumnbass':'Drum & Bass','jungle':'Drum & Bass','dubstep':'Dubstep','house':'House','techno':'Techno','disco':'Disco','breakbeat':'Breakbeat'}
ok={'electronic','dance','club','edm','electronica','bass','progressive','clubdance'}
for l in open('jamendo/autotagging_genre.tsv').read().splitlines()[1:]:
    p=l.split('\t'); tags={x[8:] for x in p[5:]}; m={J[x] for x in tags if x in J}
    if 'deephouse' in tags: m-={'House'}
    if len(m)==1 and not tags-ok-set(J): rows.append(('jam',p[0].split('_')[1].lstrip('0'),m.pop(),'jam'+p[1],'CC'))
df=pd.DataFrame(rows,columns='source id genre artist licence'.split()).drop_duplicates(['source','id'])
print(df.groupby(['genre','source']).size().unstack(fill_value=0).assign(artists=df.groupby('genre').artist.nunique()))
df=df.sample(frac=1,random_state=7); df=df[df.groupby(['genre','artist']).cumcount()<5]
# interleave sources so each genre mixes origins; fetch.py stops at its per-genre clip target
df['r']=df.groupby(['genre','source']).cumcount(); df=df.sort_values('r').drop(columns='r')
df.to_csv('manifest.csv',index=False); print(len(df))
