from audio_lab import *
import subprocess,sys
from faster_whisper import WhisperModel
d=Path(sys.argv[1])
d.mkdir(exist_ok=True)
def flite(name,text,voice):
    p=d/(name+".wav")
    subprocess.run(["ffmpeg","-v","error","-n","-f","lavfi","-i",f"flite=text='{text}':voice={voice}",str(p)],check=True)
    return audio(p)
sentence="The garden is quiet today and the children are reading their books under a tree. "
x=flite("long",sentence*14,"slt")[:720000]
assert len(x)==720000
write(d/"ref.wav",x,16000)
model=WhisperModel("small",device="cpu",compute_type="int8",local_files_only=True,cpu_threads=4)
save(d/"check.json",dict(q=quality(x),asr=recognize(model,x,"en")))
t="Please set a timer for ten minutes."
a=flite("anchor",t,"slt")
b=flite("sample",t,"rms")
def analyze(y):
    return dict(metrics=features(y),asr={k:score(t,v,[["ten","10","दस"]]) for k,v in recognize(model,y,"mix").items()})
u,v=analyze(a),analyze(b)
save(d/"results.json",dict(anchor=u,sample=v,delta=compare(v["metrics"],u["metrics"])))
