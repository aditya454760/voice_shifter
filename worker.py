import sys, time, random, threading, subprocess
from pathlib import Path
from audio_lab import *

def load_chatter(weights,device):
    """Avoid the eager Chinese-only model download in Chatterbox 0.1.7."""
    from unittest.mock import patch
    from chatterbox import mtl_tts
    from chatterbox.models.tokenizers import tokenizer
    class OfflineChinese:
        def __init__(self, model_dir):
            pass
        def __call__(self, text):
            raise ValueError("Chinese requires a locally provisioned segmenter.")
    # Only affect this model's construction. Keep the original multilingual
    # vocabulary, language tags, text normalization and speech models.
    with patch.object(tokenizer, "ChineseCangjieConverter", OfflineChinese):
        return mtl_tts.ChatterboxMultilingualTTS.from_local(weights,device=device)

def arguments(mode,row,ref,verified,auto):
    if mode=="chatter":
        return dict(text=row["text"],language_id=row.get("route",row["lang"]),audio_prompt_path=ref)
    args=dict(text=row["text"],reference_wav_path=ref)
    if mode in ("verified","auto"):
        args.update(prompt_wav_path=ref,prompt_text=verified if mode=="verified" else auto)
    return args

def cached(out, d):
    meta = out.with_suffix(".json")
    if not out.exists() or not meta.exists():
        return False
    report = read(meta)
    if (report.get("sha256") != digest(out)
            or report.get("reference_sha256") != digest(d/"reference.wav")
            or report.get("plan_sha256") != digest(d/"plan.json")):
        raise ValueError("Stale sample, prepare a fresh run: " + out.name)
    return True


def vox_options(plan, device):
    enabled = plan.get("compact_vox", False)
    if type(enabled) is not bool or (enabled and device != "cpu"):
        raise ValueError("compact_vox requires a boolean and CPU inference")
    if enabled:
        return dict(inference_timesteps=6, max_len=68, retry_badcase=False)
    return {}


def run(d,engine,weights,device,only=None):
    import torch,psutil,soundfile as sf
    from importlib.metadata import version
    from lab import checked
    plan=checked(d.parent,d)
    cuda=device=="cuda"
    clock=time.perf_counter
    start=clock()
    if engine=="chatter":
        m=load_chatter(weights,device)
        sr=m.sr
        print("Loaded offline Chatterbox",flush=True)
    else:
        options = vox_options(plan, device)
        from identity import check_model, VOX_FILES
        check_model(Path(weights), VOX_FILES)
        from voxcpm import VoxCPM
        if read(Path(weights)/"config.json").get("architecture","").lower()!="voxcpm2":
            raise ValueError("Expected VoxCPM2")
        m=VoxCPM(weights,enable_denoiser=False,optimize=False,device=device)
        if options:
            from compact_vox import pack
            pack(m)
        sr=m.tts_model.sample_rate
    if cuda: torch.cuda.synchronize()
    load=clock()-start
    proc=psutil.Process()
    for job in plan["jobs"]:
        if job["engine"]!=engine or (only and job["mode"]!=only): continue
        if checked(d.parent,d) != plan:
            raise ValueError("Plan changed during generation")
        name=job["name"]
        print("Processing",name,flush=True)
        out=d/(name+".wav")
        if cached(out, d): continue
        args=arguments(job["mode"],plan["tests"][job["index"]],str(d/"reference.wav"),plan["verified"],plan["automatic"])
        settings=job.get("settings",{})
        if settings:
            if engine!="chatter" or set(settings)-{"exaggeration","cfg_weight","temperature"}:
                raise ValueError("Unexpected model settings")
            args.update(settings)
        if engine == "vox" and options:
            args.update(options)
            settings = dict(compact_vox=True, **options)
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
        save(out.with_suffix(".json"),dict(plan_sha256=digest(d/"plan.json"),settings=settings,reference_sha256=digest(d/"reference.wav"),load_s=load,generation_s=elapsed,device=device,sample_rate=sr,
             output_s=len(y)/sr,rtf=elapsed*sr/len(y),rss_bytes=max(rss+[proc.memory_info().rss]),
             gpu_allocated_bytes=torch.cuda.max_memory_allocated() if cuda else None,
             encoder_window_s=m.ENC_COND_LEN/16000 if engine=="chatter" else None,
             decoder_window_s=m.DEC_COND_LEN/sr if engine=="chatter" else None,
             torch_version=str(torch.__version__),package_version=version("chatterbox-tts" if engine=="chatter" else "voxcpm"),
             sha256=digest(out)))
if __name__=="__main__":
    run(Path(sys.argv[1]),*sys.argv[2:])
