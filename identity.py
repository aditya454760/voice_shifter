"""Offline speaker comparison for prepared 45-second studies."""
import csv
import hashlib
import subprocess
from pathlib import Path

from audio_lab import read, digest


def need(ok, why):
    if not ok:
        raise ValueError(why)


def check_model(folder, names):
    """Verify local files against a trusted Hugging Face metadata snapshot."""
    files = {f["rfilename"]: f for f in read(folder/"manifest.json")["siblings"]}
    for name in names:
        path = folder/name
        info = files[name]
        need(path.stat().st_size == info["size"], "Incomplete " + name)
        if info.get("lfs"):
            valid = digest(path) == info["lfs"]["sha256"]
        else:
            data = path.read_bytes()
            header = b"blob %d" % len(data) + bytes([0])
            valid = hashlib.sha1(header + data).hexdigest() == info["blobId"]
        need(valid, "Checksum failed: " + name)


VOX_FILES = ("model.safetensors", "audiovae.pth", "config.json", "tokenizer.json",
             "tokenizer_config.json", "special_tokens_map.json", "tokenization_voxcpm2.py")


def encoder(folder):
    check_model(folder, ["embedding_model.ckpt", "hyperparams.yaml"])
    import numpy as np,torch
    from speechbrain.lobes.features import Fbank
    from speechbrain.processing.features import InputNormalization
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
    torch.set_num_threads(5)
    feat=Fbank(n_mels=80).eval()
    norm=InputNormalization(norm_type="sentence",std_norm=False).eval()
    model=ECAPA_TDNN(input_size=80,channels=[1024,1024,1024,1024,3072],kernel_sizes=[5,3,3,3,1],dilations=[1,2,3,4,1],attention_channels=128,lin_neurons=192)
    model.load_state_dict(torch.load(folder/"embedding_model.ckpt",map_location="cpu",weights_only=True),strict=True)
    model.eval()
    @torch.inference_mode()
    def embedding(p):
        data=subprocess.check_output(["ffmpeg","-nostdin","-v","error","-protocol_whitelist","file","-i",str(p),"-ac","1","-ar","16000","-f","f32le","-"])
        x=torch.from_numpy(np.frombuffer(data,dtype="<f4").copy()).reshape(1,-1)
        need(x.numel()>8000 and torch.isfinite(x).all() and x.abs().max()>.001,"Invalid audio "+p.name)
        lengths=torch.ones(1)
        z=model(norm(feat(x),lengths),lengths).flatten()
        need(z.numel()==192 and torch.isfinite(z).all() and z.norm()>0,"Invalid embedding")
        return z/z.norm()
    return embedding


def compare_holds(embedding, holds, clips):
    need(len(holds) >= 2, "At least two independent takes required")
    vectors = [embedding(path) for path in holds]
    for i, vector in enumerate(vectors):
        for j in range(i):
            yield f"held{i}", f"held{j}", float(vector @ vectors[j])
    for label, path in clips:
        vector = embedding(path)
        values = [float(vector @ h) for h in vectors]
        for i, value in enumerate(values):
            yield label, f"held{i}", value
        yield label, "mean", sum(values)/len(values)


def score(base, d, plan):
    from worker import cached
    holds = [d/f"held{i}.wav" for i in range(len(plan["tests"]))]
    clips = [("reference", d/"reference.wav")]
    for job in plan["jobs"]:
        if job["mode"] in ("reference", "chatter"):
            path = d/(job["name"]+".wav")
            need(cached(path, d), "Missing sample " + job["name"])
            clips.append((job["name"], path))
    folder = base/read(base/"runtime.json")["ecapa"]
    rows = list(compare_holds(encoder(folder), holds, clips))
    with (d/"identity.csv").open("w", newline="", encoding="utf8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["clip", "comparison", "cosine"])
        writer.writerows(rows)
