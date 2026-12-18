"""Broad genre -> subgenres. Broad score = sum of its subgenres' scores, so one model answers at both levels."""
TREE={'House':['House','Deep House','Tech House'],
 'Techno':['Techno','Hard Techno','Dub Techno','Minimal','Acid'],
 'Trance':['Trance','Psytrance'],
 'Drum & Bass':['Drum & Bass'],
 'Bass / Breaks':['Dubstep','UK Garage','Breakbeat','Electro'],
 'Hardcore':['Hardcore','Breakcore'],
 'Hip Hop':['Hip Hop'],
 'Disco / Funk / Soul':['Disco','Soul / Funk'],
 'Reggae / Dub':['Dub / Reggae'],
 'Ambient / Downtempo':['Ambient','Downtempo','IDM'],
 'Rock / Blues':['Rock','Blues'],'Pop':['Pop'],'Folk':['Folk'],'Jazz':['Jazz'],'Classical':['Classical']}
PARENT={c:p for p,cs in TREE.items() for c in cs}
def roll(P,G):
    import numpy as np
    B=list(TREE); return np.stack([P[:,[i for i,g in enumerate(G) if PARENT[g]==b]].sum(1) for b in B],1),np.array(B)
