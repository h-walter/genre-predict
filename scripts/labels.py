"""Free-text tags -> one genre, or None when tags are absent or disagree."""
import re
TAG={ # normalised tag -> genre
 'House':'house,classic house,chicago house,funky house,jackin house,french house,soulful house,electro house',
 'Deep House':'deep house','Tech House':'tech house','Progressive House':'progressive house',
 'Acid':'acid,acid techno,acid house,acid trance',
 'Techno':'techno,detroit techno,detroit,industrial techno','Hard Techno':'hard techno,hardtechno,schranz,hardgroove,hard groove',
 'Dub Techno':'dub techno,dubtechno','Minimal':'minimal techno,minimal house,microhouse,micro house,minimal tech',
 'Trance':'trance,progressive trance,uplifting trance,hard trance,tech trance,vocal trance','Psytrance':'psytrance,psy trance,goa,goa trance,psychedelic trance,full on,fullon,darkpsy,dark psy',
 'Electro':'electro,electro funk,miami bass',
 'Breakbeat':'breakbeat,breaks,break beat,breakbeats,nu skool breaks,big beat,bigbeat',
 'Drum & Bass':'drum and bass,drum & bass,drum n bass,drum n\' bass,drum\'n\'bass,drum\'n bass,drumnbass,drum bass,dnb,d&b,d\'n\'b,jungle,neurofunk,liquid funk,liquid dnb,ragga jungle,darkstep,techstep',
 'Dubstep':'dubstep,brostep','UK Garage':'uk garage,ukg,2 step,2step,speed garage,bassline,future garage,uk funky',
 'Hardcore':'gabber,gabba,speedcore,terrorcore,happy hardcore,hardcore techno,frenchcore,hardstyle,industrial hardcore,uk hardcore,splittercore',
 'Breakcore':'breakcore,mashcore','Footwork':'footwork,juke,chicago juke','Disco':'disco,nu disco,nudisco,italo disco,italo',
 'IDM':'idm,intelligent dance music,glitch','Ambient':'ambient,dark ambient,drone,drone ambient',
 'Downtempo':'downtempo,down tempo,trip hop,triphop,chillout,chill out','Dub / Reggae':'dub,reggae,dub reggae,dancehall,roots reggae',
 'Hip Hop':'hip hop,hiphop,rap,instrumental hip hop,trap,boom bap'}
T={t:g for g,ts in TAG.items() for t in ts.split(',')}
# A general tag beside its own subgenre is agreement, not conflict.
PARENT={'Deep House':{'House'},'Tech House':{'House','Techno'},'Progressive House':{'House'},'UK Garage':{'House'},'Disco':{'House'},
 'Hard Techno':{'Techno'},'Dub Techno':{'Techno','Dub / Reggae'},'Minimal':{'Techno','House'},'Acid':{'Techno','House'},'Psytrance':{'Trance'},
 'Breakcore':{'Hardcore'},'Footwork':{'House'}}
def norm(t): return re.sub(r'\s+',' ',re.sub(r'[-_/.]+',' ',t.lower())).strip()
def tags(subject):
    s=subject if isinstance(subject,list) else [subject or '']
    return [norm(x) for y in s for x in re.split(r'[;,]',y) if x.strip()]
def genre(subject):
    ts=tags(subject); gs={T[t] for t in ts if t in T}
    # bare "minimal" only means the dance genre next to techno/house
    if 'minimal' in ts and gs and gs<={'Techno','House','Tech House','Deep House'}: gs={'Minimal'} if gs<={'Techno','House'} else gs
    for g in list(gs): gs-=PARENT.get(g,set())
    return gs.pop() if len(gs)==1 else None
if __name__=='__main__':
    assert genre(['Techno','Hard-Techno'])=='Hard Techno'
    assert genre('house; deep house')=='Deep House'
    assert genre(['techno','minimal'])=='Minimal'
    assert genre(['minimal','piano']) is None
    assert genre(['trance','dubstep']) is None
    assert genre(["Drum'n'Bass",'jungle'])=='Drum & Bass'
    print('ok')
