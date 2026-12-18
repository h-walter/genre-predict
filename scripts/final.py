"""Fix cut-offs on the choice half, then score the final half once, fine-tuned model only."""
import warnings; warnings.filterwarnings('ignore')
import sys,re; src=open('scripts/gs_ft.py').read().split("c=pd.read_csv('clips.csv'")[0]; sys.argv=['x',sys.argv[1] if len(sys.argv)>1 else 'models/ft_all.pt']; exec(src)
SUB={'deep-house':'Deep House','tech-house':'Tech House','trance':'Trance','psy-trance':'Psytrance','techno':'Techno','house':'House','minimal':'Minimal','dubstep':'Dubstep','breaks':'Breakbeat','drum-and-bass':'Drum & Bass'}
Q,B=roll(PF,G); pb=B[Q.argmax(1)]; cf=Q.max(1); ok=np.array([p in BP.get(l,[]) for p,l in zip(pb,L)])
S=np.array([[p[j] if PARENT[g]==b else -1 for j,g in enumerate(G)] for p,b in zip(PF,pb)]); sg=G[S.argmax(1)]; sc=S.max(1); sok=np.array([SUB.get(l)==g for l,g in zip(L,sg)])
inb=np.array([l in BP for l in L]); ins=np.isin(L,list(SUB))&np.isin(pb,['House','Techno','Trance','Bass / Breaks'])
def cut(conf,o,t):
    i=np.argsort(-conf); a=np.cumsum(o[i])/np.arange(1,len(i)+1); h=np.where(a>=t)[0]; return conf[i[h[-1]]] if len(h) else 9
ch=half; C=cut(cf[inb&ch],ok[inb&ch],.9); CS=cut(sc[ins&ch],sok[ins&ch],.75); print(f'cut-offs from choice half: broad {C:.2f}, subgenre {CS:.2f}')
for n,h in(('choice',ch),('FINAL',~ch)):
    m=inb&h; t3=np.mean([bool(set(B[np.argsort(-q)[:3]])&set(BP[l])) for q,l in zip(Q[m],L[m])]); f=m&(cf>=C); s=ins&h; sf=s&(sc>=CS); se=1.96*(ok[f].mean()*(1-ok[f].mean())/f.sum())**.5
    print(f'{n}: {m.sum()} tracks | every track {ok[m].mean():.1%}, top3 {t3:.1%} | fills in {f.sum()/m.sum():.0%}, right {ok[f].mean():.1%} (+/-{se:.1%}) | subgenre: every track {sok[s].mean():.1%}; given on {sf.sum()/s.sum():.0%}, right {sok[sf].mean():.1%}')
m=inb&~ch
for g in sorted(set(L[m])): k=m&(L==g); print(f'   {g:22}{k.sum():4} right {ok[k].mean():.0%}  filled {np.mean(cf[k]>=C):.0%}')
t=inb&(L=='techno'); print('techno, all:',pd.Series(pb[t]).value_counts().to_dict(),'| of misses filled in:',pd.Series(pb[t&~ok&(cf>=C)]).value_counts().to_dict(),'| techno in top3',np.mean([('Techno' in B[np.argsort(-q)[:3]]) for q in Q[t]]).round(2))
