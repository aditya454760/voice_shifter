import sys, time, random, threading, subprocess
from pathlib import Path
from audio_lab import *

def arguments(mode,row,ref,verified,auto):
    if mode=="chatter":
        return dict(text=row["text"],language_id=row.get("route",row["lang"]),audio_prompt_path=ref)
    args=dict(text=row["text"],reference_wav_path=ref)
    if mode in ("verified","auto"):
        args.update(prompt_wav_path=ref,prompt_text=verified if mode=="verified" else auto)
    return args

def run(d,engine,weights,device):
    import torch,psutil,soundfile as sf
    from importlib.metadata import version
    plan=read(d/"plan.json")
    cuda=device=="cuda"
    clock=time.perf_counter
    start=clock()
    if engine=="chatter":
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        m=ChatterboxMultilingualTTS.from_local(weights,device=device)
        sr=m.sr
    else:
        from voxcpm import VoxCPM
        if read(Path(weights)/"config.json").get("architecture","").lower()!="voxcpm2":
            raise ValueError("Expected VoxCPM2")
        m=VoxCPM(weights,enable_denoiser=False,optimize=False,device=device)
        sr=m.tts_model.sample_rate
    if cuda: torch.cuda.synchronize()
    load=clock()-start
    proc=psutil.Process()
    for job in plan["jobs"]:
        if job["engine"]!=engine: continue
        name=job["name"]
        out=d/(name+".wav")
        if out.exists() and out.with_suffix(".json").exists(): continue
        args=arguments(job["mode"],plan["tests"][job["index"]],str(d/"reference.wav"),plan["verified"],plan["automatic"])
        random.seed(job["seed"])
        np.random.seed(job["seed"])
        torch.manual_seed(job["seed"])
        if cuda: torch.cuda.reset_peak_memory_stats()
        rss=[proc.memory_info().rss]
        stop=threading.Event()
        def monitor():
            while not stop.wait(.05): rss.append(proc.memory_info().rss)
        thread=threading.Thread(target=monitor,daemon=True)
        thread.start()
        start=clock()
        try:
            with torch.inference_mode():
                y=m.generate(**args)
                if torch.is_tensor(y): y=y.detach().float().cpu().numpy()
                if cuda: torch.cuda.synchronize()
        finally:
            stop.set()
            thread.join()
        elapsed=clock()-start
        y=np.asarray(y).squeeze()
        if y.ndim!=1 or len(y)<sr*.15 or not np.isfinite(y).all() or np.max(abs(y))<1e-5:
            raise ValueError("Invalid waveform")
        sf.write(out,y,sr,subtype="FLOAT")
        save(out.with_suffix(".json"),dict(load_s=load,generation_s=elapsed,device=device,sample_rate=sr,
             output_s=len(y)/sr,rtf=elapsed*sr/len(y),rss_bytes=max(rss+[proc.memory_info().rss]),
             gpu_allocated_bytes=torch.cuda.max_memory_allocated() if cuda else None,
             encoder_window_s=m.ENC_COND_LEN/16000 if engine=="chatter" else None,
             decoder_window_s=m.DEC_COND_LEN/sr if engine=="chatter" else None,
             torch_version=str(torch.__version__),package_version=version("chatterbox-tts" if engine=="chatter" else "voxcpm"),
             sha256=digest(out)))
if __name__=="__main__":
    run(Path(sys.argv[1]),*sys.argv[2:])
