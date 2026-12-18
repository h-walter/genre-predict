"""Train on embeddings and score with whole artists held out. usage: train.py emb.npz [drop,genres]"""
import warnings; warnings.filterwarnings('ignore')
import sys,json,numpy as np,pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler,normalize
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix,balanced_accuracy_score
z=np.load(sys.argv[1]); X=z['X']; X=X.mean(1) if X.ndim==3 else X
c=pd.read_csv('clips.csv',dtype=str,keep_default_na=False).drop_duplicates('file').set_index('file'); c=c.loc[z['files']]
keep=~c.genre.isin(sys.argv[2].split(',') if len(sys.argv)>2 else []).values
X,c=X[keep],c[keep]; y=c.genre.values; G=sorted(set(y)); print(len(y),'clips',c.artist.nunique(),'artists',len(G),'genres')
def model(): return make_pipeline(StandardScaler(),LogisticRegression(C=0.003,max_iter=2000,class_weight='balanced'))
P=np.zeros((len(y),len(G)))
for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=1).split(X,y,c.artist):
    assert not set(c.artist.iloc[tr])&set(c.artist.iloc[te]); P[te]=model().fit(X[tr],y[tr]).predict_proba(X[te])
p=np.array(G)[P.argmax(1)]; top3=np.array([y[i] in np.array(G)[np.argsort(-P[i])[:3]] for i in range(len(y))])
print(f'top1 {np.mean(p==y):.3f}  balanced {balanced_accuracy_score(y,p):.3f}  top3 {top3.mean():.3f}  chance {1/len(G):.3f}')
conf=P.max(1)
for t in (.3,.4,.5,.6,.7): print(f'  only answer when >= {t}: answers {np.mean(conf>=t):.0%}, right {np.mean((p==y)[conf>=t]):.0%}')
M=confusion_matrix(y,p,labels=G)
for i,g in enumerate(G):
    o=np.argsort(-M[i]); print(f'{g:16} n={M[i].sum():4} recall {M[i,i]/M[i].sum():.2f} prec {M[i,i]/max(1,M[:,i].sum()):.2f}  ->',', '.join(f'{G[j]} {M[i,j]}' for j in o if j!=i and M[i,j])[:90])
np.savez('emb/oof.npz',files=z['files'][keep],P=P,G=np.array(G))
