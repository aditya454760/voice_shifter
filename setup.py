"""Run with a clean Python 3.11 or 3.12. Only setup needs a connection."""
from pathlib import Path
import subprocess,sys,venv,os,json
base=Path(sys.argv[1]).resolve()
base.mkdir(parents=True,exist_ok=True)
runtime={}
for role,packages,repo in [
    ("eval",["torch==2.6.0","torchaudio==2.6.0","speechbrain>=1.0.3,<1.1","faster-whisper==1.2.1","numpy<2","psutil","fastapi","uvicorn","huggingface-hub<1"],"speechbrain/spkrec-ecapa-voxceleb"),
    ("chatter",["chatterbox-tts==0.1.7","psutil","soundfile","setuptools<81"],"ResembleAI/chatterbox"),
    ("vox",["voxcpm","psutil","soundfile"],"openbmb/VoxCPM2")]:
    env=base/"envs"/role
    python=env/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    weights=base/"weights"/role
    venv.create(env,with_pip=True)
    def run(*args): subprocess.run([str(python),*args],check=True)
    run("-m","pip","install","--upgrade","pip")
    run("-m","pip","install",*packages)
    run("-m","pip","check")
    (base/(role+".lock.txt")).write_bytes(subprocess.check_output([str(python),"-m","pip","freeze"]))
    run("-c","from huggingface_hub import snapshot_download; import sys; snapshot_download(sys.argv[1],local_dir=sys.argv[2])",repo,str(weights))
    if role=="eval":
        run("-c","from faster_whisper.utils import download_model; download_model('small')")
        runtime["ecapa"]=str(weights)
    else: runtime[role]=dict(python=str(python),weights=str(weights),device="cpu")
cfg=base/"runtime.json"
if not cfg.exists(): cfg.write_text(json.dumps(runtime,indent=2),encoding="utf8")
