"""Blind, clip-specific timing and emphasis trial on a prepared study output."""
import argparse
import secrets
import subprocess
import wave
from pathlib import Path

import numpy as np

from audio_lab import audio, digest, save
from lab import checked
from worker import cached

sr = 16000


def shorten(y, centers):
 z=y.copy()
 for center in reversed(centers):
  best=None
  n=round(center*sr)
  for a in range(n-240,n+201,8):
   for skip in range(112,200,2):
    l=z[a:a+240];r=z[a+skip:a+skip+240]
    cost=np.sum((l-r)**2)/(np.sum(l*l+r*r)+1e-10)+.02*((skip-150)/40)**2
    if best is None or cost<best[0]:best=(cost,a,skip)
  _,a,k=best
  w=.5-.5*np.cos(np.linspace(0,np.pi,240))
  z=np.r_[z[:a],(1-w)*z[a:a+240]+w*z[a+k:a+k+240],z[a+k+240:]]
 return z


def variants(x, centers, start, end, gain_db):
    # Keep the entire join search and crossfade within the selected recording.
    if (not centers or not 0 <= start < end <= len(x)/sr or not 0 < gain_db <= 6
            or any(not .02 <= c <= len(x)/sr - .05 for c in centers)
            or any(b-a < .06 for a, b in zip(centers, centers[1:]))
            or any(start-.05 < c < end+.02 for c in centers)):
        raise ValueError("Check timing, separation and gain")
    t = np.arange(len(x))/sr
    envelope = np.sin(np.pi*np.clip((t-start)/(end-start), 0, 1))**2
    stressed = x * 10**(gain_db*envelope/20)
    return dict(original=x, pace=shorten(x, centers), stress=stressed,
                joint=shorten(stressed, centers))


def loud(y):
 return float(subprocess.check_output(['ffmpeg','-nostdin','-hide_banner','-nostats','-loglevel','info','-f','f32le','-ar',str(sr),'-ac','1','-i','pipe:0','-filter:a','ebur128','-f','null','-'],input=y.astype('<f4').tobytes(),stderr=subprocess.STDOUT).decode().split('I:')[-1].split()[0])


def export(folder, versions):
    levels = {k: loud(y) for k, y in versions.items()}
    if min(levels.values()) <= -70:
        raise ValueError("Insufficient signal for loudness matching")
    target = min([-22.] + [levels[k]+20*np.log10(.88/np.max(abs(y)))
                           for k, y in versions.items()])
    names = list(versions)
    secrets.SystemRandom().shuffle(names)
    folder.mkdir()
    panel = folder/"listen"
    panel.mkdir()
    key = {}
    for token, k in enumerate(names, 1):
        y = versions[k]*10**((target-levels[k])/20)
        path = panel/f"{token}.wav"
        pcm = np.rint(y*32767).astype("<i2")
        with wave.open(str(path), "wb") as fp:
            fp.setparams((1, 2, sr, 0, "NONE", ""))
            fp.writeframes(pcm.tobytes())
        level = loud(pcm.astype(float)/32768)
        if abs(level-target) >= .25:
            raise ValueError("Loudness mismatch")
        key[str(token)] = dict(condition=k, sha256=digest(path), seconds=len(y)/sr, LUFS=level)
    save(folder/"key.json", key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("job")
    parser.add_argument("--centers", type=float, nargs="+", required=True)
    parser.add_argument("--stress", type=float, nargs=2, required=True)
    parser.add_argument("--gain", type=float, required=True)
    args = parser.parse_args()
    d = args.study.resolve()/"run45"
    plan = checked(d.parent, d)
    if Path(args.job).name != args.job or args.job not in [j["name"] for j in plan["jobs"]]:
        parser.error("Unknown job")
    source = d/(args.job+".wav")
    if not cached(source, d):
        parser.error("Generate the sample first")
    folder = d/("trial-"+args.job)
    export(folder, variants(audio(source), args.centers, *args.stress, args.gain))
    save(folder/"trial.json", dict(source_sha256=digest(source), centers=args.centers,
                                   stress=args.stress, gain_db=args.gain))
