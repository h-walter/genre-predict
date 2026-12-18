"""Read genre/artist tags and duration from audio files (read-only). usage: tags.py list.txt out.csv"""
import sys,json,csv,subprocess,collections,concurrent.futures as cf
fs=[l.rstrip('\n') for l in open(sys.argv[1])]
def g(f):
    j=json.loads(subprocess.run(['ffprobe','-v','error','-show_entries','format_tags:format=duration','-of','json',f],capture_output=True,text=True).stdout or '{}').get('format',{})
    t={k.lower():v for k,v in j.get('tags',{}).items()}; return f,t.get('genre',''),t.get('artist',''),float(j.get('duration',0))
with cf.ThreadPoolExecutor(8) as ex: R=list(ex.map(g,fs))
w=csv.writer(open(sys.argv[2],'w')); w.writerow(['file','genre','artist','dur']); w.writerows(R)
print(collections.Counter(r[1] for r in R).most_common(30))
