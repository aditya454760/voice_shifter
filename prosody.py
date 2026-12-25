from pathlib import Path
import numpy as np, subprocess,json
def load(p,sr=16000):
 return np.frombuffer(subprocess.check_output(['ffmpeg','-nostdin','-v','error','-protocol_whitelist','file','-i',str(p),'-ac','1','-ar',str(sr),'-f','f32le','-']),'<f4')
def measure(x):
 frames=x[:len(x)//320*320].reshape(-1,320)
 level=10*np.log10(1e-12+np.mean(frames**2,axis=1))
 cut=np.percentile(level,90)-25
 quiet=level<cut
 edges=np.flatnonzero(np.diff(np.r_[False,quiet,False])).reshape(-1,2)
 gaps=[(round(a*.02,2),round(b*.02,2)) for a,b in edges if b-a>=8 and a and b<len(level)]
 pitches=np.zeros(len(level))
 for j,y in enumerate(np.lib.stride_tricks.sliding_window_view(x,800)[::320]):
  y=y-y.mean()
  if quiet[j+1]:continue
  r=np.correlate(y,y,'full')[799:]
  e=np.r_[0.,np.cumsum(y*y,dtype=float)]
  k=np.arange(39,245)
  z=r[k]/np.sqrt(np.maximum(e[800-k]*(e[-1]-e[k]),1e-18))
  peaks=np.where((z[1:-1]>z[:-2])&(z[1:-1]>=z[2:])&(z[1:-1]>.64))[0]+1
  if len(peaks):pitches[j+1]=16000/k[peaks[z[peaks]>=.93*z[peaks].max()][0]]
 return level,pitches,gaps
def stats(l,f):
 v=f>0
 if sum(v)<5:return {}
 return dict(pitch=round(float(np.median(f[v])),1),span=round(float(12*np.log2(np.percentile(f[v],90)/np.percentile(f[v],10))),1),levelspread=round(float(np.ptp(np.percentile(l[v],[10,90]))),1),rms=round(float(np.median(l[v])),1))

def summarize(path):
    samples = load(Path(path).resolve())
    if len(samples) < 800:
        raise ValueError("Provide at least 50 ms of audio")
    level, pitch, gaps = measure(samples)
    start = np.argmax(pitch > 0)
    return dict(duration=len(samples)/16000, gaps=gaps,
                overall=stats(level, pitch),
                first=stats(level[start:start+50], pitch[start:start+50]),
                rest=stats(level[start+50:], pitch[start+50:]))

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Measure local speech timing and pitch")
    parser.add_argument("files", nargs="+")
    print(json.dumps([summarize(f) for f in parser.parse_args().files], indent=2))
