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

def acoustic_profile(x,l,f,g):
 good=np.where(l>np.percentile(l,90)-25)[0]
 valid=(f>65)&(f<300)
 mat=np.lib.stride_tricks.sliding_window_view(x,800)[::320]
 idx=np.where(valid[1:len(mat)+1])[0]
 if len(idx)<5 or not len(good) or not np.any(valid[1:] & valid[:-1]): return {}
 y=mat[idx].astype(float);y-=y.mean(1,keepdims=True)
 p=abs(np.fft.rfft(y*np.hanning(800),2048))**2
 freq=np.fft.rfftfreq(2048,1/16000)
 band=lambda a,b:p[:,(freq>=a)&(freq<b)].sum(1)+1e-13
 db=lambda a,b:10*np.log10(a/b)
 low=db(band(70,250),band(250,2000))
 tilt=db(band(70,1000),band(1000,4000))
 h=lambda n:np.max(np.where(abs(freq[None,:]-n*f[idx+1,None])<22,p,0),axis=1)+1e-12
 hh=db(h(1),h(2))
 corr=[]
 for w,F in zip(y,f[idx+1]):
  k=int(round(16000/F));a=w[:-k];b=w[k:]
  corr.append(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-10))
 vf=f[valid];j=np.where(valid[1:]&valid[:-1])[0]
 jump=abs(12*np.log2(f[j+1]/f[j]))
 a=stats(l,f)
 end=good[-1]+1;start=good[0]
 result=dict(rms=a['rms'],duration=len(x)/16000,active_span=(end-start)*.02,low_db=np.median(low),tilt_db=np.median(tilt),H1_H2_db=np.median(hh),periodicity=np.median(corr),pitch_hz=a['pitch'],pitch_span_st=a['span'],level_range_db=a['levelspread'],pitch_step_p90_st=np.percentile(jump,90),pauses=sum(u>=start*.02 and v<=end*.02 for u,v in g),pause_fraction=sum(v-u for u,v in g if u>=start*.02 and v<=end*.02)/((end-start)*.02))
 return {k:round(float(v),4) for k,v in result.items()}

def summarize(path):
    samples = load(Path(path).resolve())
    if len(samples) < 800:
        raise ValueError("Provide at least 50 ms of audio")
    level, pitch, gaps = measure(samples)
    start = np.argmax(pitch > 0)
    return dict(duration=len(samples)/16000, gaps=gaps,
                overall=stats(level, pitch), acoustic=acoustic_profile(samples,level,pitch,gaps),
                first=stats(level[start:start+50], pitch[start:start+50]),
                rest=stats(level[start+50:], pitch[start+50:]))

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Measure local speech timing and pitch")
    parser.add_argument("files", nargs="+")
    print(json.dumps([summarize(f) for f in parser.parse_args().files], indent=2))
