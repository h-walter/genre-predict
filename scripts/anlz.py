"""Read a track's path, beat grid and phrases from rekordbox ANLZ files (read-only). Mirrors TuneOx's crates/tuneox-pioneer/src/anlz.rs."""
import struct
MASK=bytes([0xCB,0xE1,0xEE,0xFA,0xE5,0xEE,0xAD,0xEE,0xE9,0xD2,0xE9,0xEB,0xE1,0xE9,0xF3,0xE8,0xE9,0xF4,0xE1])
def sections(b):
    o=struct.unpack('>I',b[4:8])[0]; out={}
    while o+12<=len(b):
        lh,lt=struct.unpack('>II',b[o+4:o+12]); out.setdefault(b[o:o+4].decode('latin1'),(b[o:o+lh],b[o+lh:o+lt])); o+=lt
        if lt==0: break
    return out
def path(b):
    h,body=sections(b)['PPTH']; return body.decode('utf-16-be').rstrip('\0')
def beats(b):
    h,body=sections(b)['PQTZ']; n=struct.unpack('>I',h[20:24])[0]
    return [(bp,t) for bp,_,t in struct.iter_unpack('>HHI',body[:8*n])]   # (position in bar 1-4, time ms)
def label(mood,k):
    if k==1: return 'Intro'
    if mood==1: return {2:'Up',3:'Down',5:'Chorus',6:'Outro'}.get(k,'Phrase')
    return 'Verse' if 2<=k<=7 else {8:'Bridge',9:'Chorus',10:'Outro'}.get(k,'Phrase')
def phrases(b):
    s=sections(b).get('PSSI')
    if not s: return None
    x=bytearray(s[0]+s[1]); el=struct.unpack('>I',x[12:16])[0]; n=struct.unpack('>H',x[16:18])[0]
    if struct.unpack('>H',x[18:20])[0]>20:
        for i in range(18,len(x)): x[i]^=(MASK[(i-18)%19]+n)&255
    mood=struct.unpack('>H',x[18:20])[0]; end=struct.unpack('>H',x[26:28])[0]
    return mood,end,[(struct.unpack('>H',x[32+i*el+2:32+i*el+4])[0],label(mood,struct.unpack('>H',x[32+i*el+4:32+i*el+6])[0])) for i in range(n)]
if __name__=='__main__':
    import sys; d=open(sys.argv[1]+'.DAT','rb').read(); e=open(sys.argv[1]+'.EXT','rb').read(); bt=beats(d)
    print(path(d),len(bt),'beats, first',bt[0][1],'ms'); print(phrases(e))
