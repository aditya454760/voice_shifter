import html,secrets
from audio_lab import *
FIELDS=["identity","naturalness","pronunciation","accent","rhythm","meaning","numbers_correct"]
def blind(d,plan,files):
    folder=d/"listen"
    folder.mkdir()
    key={}
    page="""<!doctype html><meta charset=utf-8><title>Listening study</title>
<style>body{max-width:820px;margin:4em auto;font:17px system-ui;color:#153347;background:#f2f6f8}article{margin:1em 0;padding:1em;background:white;border-radius:12px}label{display:inline-grid;margin:8px;font-size:14px}select,button{padding:10px}button{background:#145c59;color:white}audio{width:100%}</style>
<h1>Listening study</h1><p>Listen to the original and all four readings with headphones. Rate each from 1 (poor) to 5 (excellent). For identity, accent and rhythm, judge the match to the original. For meaning, judge the intended message. Mark numbers yes only if all values were preserved. Use N/A if none.</p><form>"""
    def render(f):
        name=secrets.token_hex(6)
        x=audio(f,24000)
        scale=min(.95/max(1e-6,float(abs(x).max())),.08/max(1e-6,float(np.sqrt(np.mean(x*x)))))
        write(folder/(name+".wav"),x*scale,24000)
        return name,f'<audio controls preload="none" src="{name}.wav"></audio>'
    for i,t in enumerate(plan["tests"]):
        page+=f'<h2>{html.escape(t["text"])}</h2>Original'+render(d/f"held{i}.wav")[1]
        items=[(j,f) for j,f in zip(plan["jobs"],files) if j["index"]==i]
        secrets.SystemRandom().shuffle(items)
        for n,(job,f) in enumerate(items):
            token,player=render(f)
            key[token]=job["name"]
            page+=f'<article data-id="{token}">Reading {n+1}{player}'
            for k in FIELDS:
                page+='<label>'+k.replace("_"," ")+'<select required name="'+k+'"><option value=""></option>'
                page+="".join(f"<option>{v}</option>" for v in (["yes","no","NA"] if k=="numbers_correct" else range(1,6)))+"</select></label>"
            page+="</article>"
    page+="""<button>Save ratings</button></form><script>
document.querySelector('form').onsubmit=e=>{
 e.preventDefault();let data={};
 for(let a of document.querySelectorAll('article')) data[a.dataset.id]=Object.fromEntries([...a.querySelectorAll('select')].map(s=>[s.name,s.value]));
 let l=document.createElement('a');l.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'}));l.download='ratings.json';l.click()
}</script>"""
    save(d/"key.json",key)
    (folder/"index.html").write_text(page,encoding="utf8")

def ratings(d,args):
    key=read(d/"key.json")
    if not args or len(set(Path(p).resolve() for p in args))!=len(args): raise ValueError("Supply distinct listener files")
    data=[read(p) for p in args]
    out={}
    for r in data:
        if r.keys()!=key.keys(): raise ValueError("Wrong panel")
    for token,name in key.items():
        values=[r[token] for r in data]
        if any(v["numbers_correct"] not in ("yes","no","NA") or any(str(v[k]) not in list("12345") for k in FIELDS[:-1]) for v in values):
            raise ValueError("Invalid rating")
        out[name]=dict(listeners=len(values),numbers=[v["numbers_correct"] for v in values],
            **{k:sum(int(v[k]) for v in values)/len(values) for k in FIELDS[:-1]})
    save(d/"listener_means.json",out)
