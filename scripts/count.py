"""Extract FMA metadata and count tracks/artists per genre, for FMA and MTG-Jamendo."""
import sys,ast,zipfile,os,collections,pandas as pd
root=sys.argv[1]; d=root+'/fma/fma_metadata'
if not os.path.exists(d+'/genres.csv'):
    with zipfile.ZipFile(root+'/fma/fma_metadata.zip') as z:
        for f in ('genres','tracks'): z.extract(f'fma_metadata/{f}.csv',root+'/fma')
g=pd.read_csv(d+'/genres.csv',index_col=0)
t=pd.read_csv(d+'/tracks.csv',index_col=0,header=[0,1],low_memory=False)
print(t['set','subset'].value_counts())
ga=t['track','genres'].map(ast.literal_eval)
x=pd.DataFrame({'g':ga,'artist':t['artist','id']}).explode('g')
s=x.groupby('g').agg(n=('artist','size'),artists=('artist','nunique'))
s['title']=g.title; s['parent']=g.parent.map(g.title); s['top']=g.top_level.map(g.title)
pd.set_option('display.width',200); pd.set_option('display.max_rows',300)
print(s[s.top.isin(['Electronic','Hip-Hop'])|s.title.str.contains('Disco|Reggae|Dub|Funk|Soul',na=False)].sort_values('n',ascending=False))
print(s.groupby('top').n.sum().sort_values())
print(t['track','license'].str.replace(r'[\d.]+.*','',regex=True).value_counts().head(15))
n=collections.Counter(); a=collections.defaultdict(set)
for l in open(root+'/jamendo/autotagging_genre.tsv').read().splitlines()[1:]:
    p=l.split('\t')
    for tag in p[5:]: n[tag]+=1; a[tag].add(p[1])
print('JAMENDO'); print('  '.join(f'{k[8:]}:{v}/{len(a[k])}' for k,v in n.most_common()))
