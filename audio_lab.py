import hashlib, json, re, unicodedata, wave
from pathlib import Path
import numpy as np

def save(p,obj):
    Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")

def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))

def digest(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def audio(p,sr=16000):
    from faster_whisper.audio import decode_audio
    x=decode_audio(str(p),sampling_rate=sr)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid audio")
    return x

def write(p,x,sr):
    with wave.open(str(p),"wb") as w:
        w.setparams((1,2,sr,0,"NONE",""))
        w.writeframes(np.rint(np.clip(x,-1,1)*32767).astype("<i2").tobytes())

def quality(x):
    from faster_whisper.vad import get_speech_timestamps
    spans=get_speech_timestamps(x,min_silence_duration_ms=350,speech_pad_ms=80)
    return dict(seconds=len(x)/16000,rms_db=float(10*np.log10(np.mean(x*x)+1e-12)),
                clipped=float(np.mean(abs(x)>=.999)),speech_fraction=sum(s["end"]-s["start"] for s in spans)/len(x),
                speech_s=[[s["start"]/16000,s["end"]/16000] for s in spans])

def norm(s):
    return " ".join("".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in unicodedata.normalize("NFKC",s).casefold()).split())

def error(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        last,row=row,[i]
        for j,y in enumerate(b,1):
            row.append(min(row[-1]+1,last[j]+1,last[j-1]+(x!=y)))
    return row[-1]/max(1,len(a))

def score(text,hyp,entities):
    a,b=norm(text),norm(hyp)
    return dict(text=hyp,wer=error(a.split(),b.split()),cer=error(a,b),
        missing=[group for group in entities if not any(" "+norm(v)+" " in " "+b+" " for v in group)],
        digits=re.findall(r"\d+(?:[.:]\d+)*",hyp))

def recognize(model,x,lang):
    return {l:"".join(s.text for s in model.transcribe(x,language=l,beam_size=5,condition_on_previous_text=False)[0]).strip()
            for l in (["en","hi"] if lang=="mix" else [lang])}

def features(x):
    # Normalized autocorrelation on 50 ms windows, 10 ms hop.
    f=[]
    for y in np.lib.stride_tricks.sliding_window_view(x,800)[::160]:
        y=y-y.mean()
        if y@y<.008: continue
        r=np.correlate(y,y,"full")[799:]
        e=np.r_[0.,np.cumsum(y*y,dtype=float)]
        k=np.arange(39,268)
        z=r[k]/np.sqrt(np.maximum(e[800-k]*(e[-1]-e[k]),1e-18))
        peaks=np.where((z[1:-1]>z[:-2])&(z[1:-1]>=z[2:])&(z[1:-1]>.60))[0]+1
        if len(peaks):
            f.append(16000/k[peaks[z[peaks]>=.93*z[peaks].max()][0]])
    q=quality(x)
    q.pop("speech_s")
    q.update(f0_hz=float(np.median(f)) if f else None,
             f0_span_st=float(12*np.log2(np.percentile(f,90)/np.percentile(f,10))) if f else None)
    return q

def compare(a,b):
    return dict(duration_ratio=a["seconds"]/b["seconds"],speech_fraction_delta=a["speech_fraction"]-b["speech_fraction"],
       pitch_delta_st=float(12*np.log2(a["f0_hz"]/b["f0_hz"])) if a["f0_hz"] and b["f0_hz"] else None,
       span_delta_st=a["f0_span_st"]-b["f0_span_st"] if None not in (a["f0_span_st"],b["f0_span_st"]) else None)
