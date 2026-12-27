import os,sys,subprocess,csv
from pathlib import Path
from audio_lab import *
os.environ.update(HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",TRANSFORMERS_OFFLINE="1")
ROOT=Path(__file__).resolve().parent

def whisper():
    from faster_whisper import WhisperModel
    return WhisperModel("small",device="cpu",compute_type="int8",local_files_only=True,cpu_threads=4)

def require_permission(c):
    from datetime import date
    if c.get("operator_terms_v1_accepted") is not True:
        raise ValueError("Read and sign TERMS.md before accepting operator terms v1")
    if c.get("consent_verified") is not True or c.get("consent_withdrawn") is not False:
        raise ValueError("Missing or withdrawn speaker permission")
    if not isinstance(c.get("consent_record"), str) or not c["consent_record"].strip():
        raise ValueError("Missing signed consent record ID")
    try:
        expiry = date.fromisoformat(c["consent_expires"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Set consent_expires to YYYY-MM-DD") from exc
    if expiry < date.today():
        raise ValueError("Speaker permission expired")


def validate(c,base):
    require_permission(c)
    if not all(c.get(k) is True for k in ["consent_verified","same_speaker","independent_takes","clean_reviewed"]):
        raise ValueError("Confirm permission and recording checks first")
    if not c["consent_record"].strip() or not c["tests"]: raise ValueError("Missing consent record or tests")
    files=[base/c["reference"]]+[base/t["held"] for t in c["tests"]]
    hashes=[digest(p) for p in files]
    if hashes!=c["approved_hashes"] or len(set(hashes))!=len(files): raise ValueError("Unapproved or repeated recording")
    for t in c["tests"]:
        if not norm(t["text"]) or t["lang"] not in ("en","hi","mix") or t.get("route",t["lang"]) not in ("en","hi"):
            raise ValueError("Check text, language and mixed-language route")
    return files

def prepare(c,base,d):
    files=validate(c,base)
    x=audio(files[0],48000)
    candidates=[]
    for i,w in enumerate(c["windows"]):
        start=round(w["start"]*48000)
        y=x[start:start+45*48000]
        if start<0 or len(y)!=45*48000 or not norm(w["verified"]): continue
        q=quality(audio_window(y))
        if q["speech_fraction"]>=.5 and q["clipped"]<.001 and q["rms_db"]>-40:
            candidates.append((q["speech_fraction"]-10*q["clipped"],i,q,y))
    if not candidates: raise ValueError("No clean 45s window with verified text")
    _,i,q,y=max(candidates,key=lambda v:v[0])
    w=c["windows"][i]
    if any(norm(t["text"]) in norm(w["verified"]) for t in c["tests"]): raise ValueError("Target already in prompt")
    d.mkdir(parents=True)
    write(d/"reference.wav",y,48000)
    hashes=[digest(d/"reference.wav")]
    tests=[]
    for j,t in enumerate(c["tests"]):
        p=d/f"held{j}.wav"
        write(p,audio(files[j+1],48000),48000)
        hashes.append(digest(p))
        if quality(audio(p))["speech_fraction"]<.15: raise ValueError("Insufficient held-out speech")
        tests.append({k:v for k,v in t.items() if k!="held"})
    if len(set(hashes))!=len(hashes): raise ValueError("Duplicate decoded audio")
    transcripts=recognize(whisper(),audio(d/"reference.wav"),w["lang"])
    automatic=transcripts[w.get("route",w["lang"])]
    if not automatic: raise ValueError("Empty ASR")
    jobs=[dict(engine="chatter" if m=="chatter" else "vox",mode=m,index=j,name=f"{m}-{j}",seed=42+j)
        for m in ("chatter","reference","verified","auto") for j in range(len(tests))]
    for job in jobs:
        if job["engine"] == "chatter":
            job["settings"] = c.get("chatter_settings", {})
    save(d/"plan.json",dict(jobs=jobs,tests=tests,compact_vox=c.get("compact_vox",False),verified=w["verified"],automatic=automatic,asr=transcripts,
        seconds=45,quality=q,start=w["start"],input_hashes=hashes,manifest=digest(base/"study.json")))

def audio_window(x):
    import av
    frame=av.AudioFrame.from_ndarray(x[None,:].copy(),format="flt",layout="mono")
    frame.sample_rate=48000
    r=av.AudioResampler(format="flt",layout="mono",rate=16000)
    return np.concatenate([f.to_ndarray().ravel() for f in r.resample(frame)+r.resample(None)])

def checked(base,d):
    c=read(base/"study.json")
    validate(c,base)
    p=read(d/"plan.json")
    if p["tests"] != [{k:v for k,v in t.items() if k!="held"} for t in c["tests"]]:
        raise ValueError("Prepared scripts differ from approved study")
    files=[d/"reference.wav"]+[d/f"held{i}.wav" for i in range(len(p["tests"]))]
    if digest(base/"study.json")!=p["manifest"] or [digest(f) for f in files]!=p["input_hashes"]:
        raise ValueError("Inputs changed, prepare a fresh run")
    return p

def generate(base,d,engines=("chatter","vox"),reference_only=False):
    plan=checked(base,d)
    cfg=read(base/"runtime.json")
    failures=[]
    for engine in engines:
        e=cfg[engine]
        try:
            subprocess.run([str((base/e["python"]).resolve()),"-I",str(ROOT/"offline_worker.py"),str(d),engine,
                 str((base/e["weights"]).resolve()),e["device"],*(["reference"] if reference_only and engine=="vox" else [])],check=True)
        except (OSError,subprocess.CalledProcessError) as exc:
            failures.append(str(exc))
    if failures: raise RuntimeError(failures)

def outputs(d,p):
    for j in p["jobs"]:
        f=d/(j["name"]+".wav")
        if digest(f)!=read(f.with_suffix(".json"))["sha256"]: raise ValueError("Output changed")
        yield f

def evaluate(base,d):
    plan=checked(base,d)
    files=list(outputs(d,plan))
    model=whisper()
    rows=[]
    for i,t in enumerate(plan["tests"]):
        anchor=None
        for j,f in [(dict(mode="human",index=i,name=f"held{i}"),d/f"held{i}.wav")]+[(j,f) for j,f in zip(plan["jobs"],files) if j["index"]==i]:
            x=audio(f)
            metrics=features(x)
            rec=recognize(model,x,t["lang"])
            if anchor is None: anchor=metrics
            rows.append(dict(**j,**metrics,**compare(metrics,anchor),
                asr={k:score(t["text"],v,t.get("entities",[])) for k,v in rec.items()},
                **(read(f.with_suffix(".json")) if j["mode"]!="human" else {})))
            save(d/"acoustics.json",rows)
    del model
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    weights=(base/read(base/"runtime.json")["ecapa"]).resolve()
    enc=EncoderClassifier.from_hparams(source=str(weights),savedir=str(d/"ecapa"),local_strategy=LocalStrategy.COPY,run_opts={"device":"cpu"})
    with torch.inference_mode():
        for row in rows:
            x=torch.from_numpy(audio(d/(row["name"]+".wav")))[None]
            v=enc.encode_batch(x).flatten()
            if row["mode"]=="human":
                target=v
                row["ecapa_cosine"]=None
            else: row["ecapa_cosine"]=float(torch.cosine_similarity(v,target,dim=0))
    save(d/"results.json",rows)
    with (d/"results.csv").open("w",encoding="utf-8-sig",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        w.writeheader()
        for r in rows: w.writerow(dict(r,asr=json.dumps(r["asr"],ensure_ascii=False)))

if __name__=="__main__":
    from listening import blind,ratings
    action,folder,*args=sys.argv[1:]
    base=Path(folder).resolve()
    d=base/"run45"
    c=read(base/"study.json")
    require_permission(c)
    if action=="hash": print(json.dumps([digest(base/f) for f in [c["reference"]]+[t["held"] for t in c["tests"]]],indent=2))
    elif action=="prepare": prepare(c,base,d)
    elif action=="paired": generate(base,d,reference_only=True)
    elif action=="identity":
        import offline_worker
        import identity
        identity.score(base,d,checked(base,d))
    elif action=="chatter": generate(base,d,("chatter",))
    elif action=="generate": generate(base,d)
    elif action=="evaluate": evaluate(base,d)
    elif action=="blind":
        p=checked(base,d)
        blind(d,p,list(outputs(d,p)))
    elif action=="ratings": ratings(d,args)
    else: raise ValueError(action)
