#!/usr/bin/env python3
"""手书 MV 检查工具。用法：
  python3 mv_check.py 影片.mp4 输出文件夹 [--ref 原曲.wav] [--cuts 切点.txt] [--hands 手部.txt]
产物：
  sheet_XX.jpg  每秒 2 帧的总览
  cut_XX.jpg    每个切点的前 1 帧 / 后 1 帧 / 后 0.5 秒
  hand_XX.jpg   手部镜头的原尺寸画面（每张 2 帧，不缩小）
  report.txt    帧数、时长、解码错误、峰值、停格、音画偏移、切点离拍点多远
切点.txt、手部.txt：每行一个影片时间（秒），# 后面是备注。
"""
import sys,os,subprocess,argparse
import numpy as np,cv2
def run(*a,**k):return subprocess.run(a,capture_output=True,**k)
def times(p):return [float(l.split('#')[0]) for l in open(p,encoding='utf8') if l.split('#')[0].strip()]
def lab(im,s):
    cv2.putText(im,s,(8,26),0,.75,(0,0,0),5,cv2.LINE_AA);cv2.putText(im,s,(8,26),0,.75,(80,220,255),2,cv2.LINE_AA);return im
def grab(cap,n):
    cap.set(cv2.CAP_PROP_POS_FRAMES,max(0,n));ok,f=cap.read();return f if ok else np.zeros((1080,1920,3),np.uint8)
def pcm(p,sr=8000):return np.frombuffer(run('ffmpeg','-v','error','-i',p,'-vn','-ac','1','-ar',str(sr),'-f','s16le','-').stdout,np.int16).astype('f4')
def main():
    P=argparse.ArgumentParser();P.add_argument('v');P.add_argument('out');P.add_argument('--ref');P.add_argument('--cuts');P.add_argument('--hands');A=P.parse_args();os.makedirs(A.out,exist_ok=True)
    R=[];cap=cv2.VideoCapture(A.v);fps=cap.get(5);N=int(cap.get(7));R.append(f'{A.v}  {int(cap.get(3))}x{int(cap.get(4))}  {fps:.3f}fps  {N}帧  {N/fps:.2f}秒  {os.path.getsize(A.v)/1e6:.1f}MB')
    R.append(f"解码错误行数：{len(run('ffmpeg','-v','error','-i',A.v,'-f','null','-').stderr.splitlines())}")
    e=run('ffmpeg','-hide_banner','-i',A.v,'-vf','freezedetect=n=0.0003:d=1.0','-af','volumedetect','-f','null','-').stderr.decode(errors='replace').splitlines()
    R+=[l.split(']')[-1].strip() for l in e if 'max_volume' in l or 'freeze_' in l]
    step=int(round(fps/2));buf=[];k=0;cap.set(1,0)
    for n in range(N):
        if not cap.grab():break
        if n%step:continue
        f=cap.retrieve()[1];buf.append(lab(cv2.resize(f,(480,270),interpolation=cv2.INTER_AREA),f'{n/fps:.1f}'))
        if len(buf)==24:cv2.imwrite(f'{A.out}/sheet_{k:02d}.jpg',np.vstack([np.hstack(buf[i:i+4]) for i in range(0,24,4)]));buf=[];k+=1
    if buf:
        buf+=[buf[0]*0]*(24-len(buf));cv2.imwrite(f'{A.out}/sheet_{k:02d}.jpg',np.vstack([np.hstack(buf[i:i+4]) for i in range(0,24,4)]))
    if A.cuts:
        rows=[]
        for t in times(A.cuts):
            n=int(round(t*fps));rows.append(np.hstack([lab(cv2.resize(grab(cap,n+d),(640,360),interpolation=cv2.INTER_AREA),f'{t:.2f} {d:+d}f') for d in(-3,1,12)]))
        for i in range(0,len(rows),5):cv2.imwrite(f'{A.out}/cut_{i//5:02d}.jpg',np.vstack(rows[i:i+5]))
    if A.hands:
        h=[lab(grab(cap,int(round(t*fps))),f'{t:.2f}') for t in times(A.hands)]
        for i in range(0,len(h),2):cv2.imwrite(f'{A.out}/hand_{i//2:02d}.jpg',np.vstack(h[i:i+2]),[1,92])
    if A.ref:
        from scipy.signal import fftconvolve
        a,b=pcm(A.v),pcm(A.ref)
        for s in np.linspace(20,len(a)/8000-25,4):
            s=int(s);x=a[s*8000:(s+10)*8000];y=b[(s-1)*8000:(s+11)*8000];c=fftconvolve(y,x[::-1],'valid');j=int(c.argmax());R.append(f'音画偏移 @{s}s：{(8000-j)/8:.2f} 毫秒  相似度 {c.max()/np.linalg.norm(x)/np.linalg.norm(y[j:j+len(x)]):.4f}')
        if A.cuts:
            import librosa
            y=pcm(A.v,22050)/32768;o=librosa.onset.onset_strength(y=y,sr=22050,hop_length=256,aggregate=np.median);T=librosa.times_like(o,sr=22050,hop_length=256)
            _,B=librosa.beat.beat_track(onset_envelope=o,sr=22050,hop_length=256,start_bpm=120,tightness=200,units='time')
            pk=np.array([T[k] for k in range(1,len(o)-1) if o[k]>=o[k-1] and o[k]>o[k+1] and o[k]>1.2*np.median(o)]);bad=0
            for t in times(A.cuts):
                d=t-pk[abs(pk-t).argmin()];db=t-B[abs(B-t).argmin()];f=min(abs(d),abs(db))>.05;bad+=f;R.append(f'切点 {t:7.2f}  离最近重音 {d*1000:+5.0f}ms  离最近拍 {db*1000:+5.0f}ms{"   ← 超过 50ms，要看" if f else ""}')
            R.append(f'超过 50ms 的切点：{bad}')
    open(f'{A.out}/report.txt','w').write('\n'.join(R)+'\n');print('\n'.join(R))
if __name__=='__main__':main()
