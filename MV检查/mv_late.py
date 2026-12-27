#!/usr/bin/env python3
"""量每个切点真正换画面的时间。用法：python3 mv_late.py 影片.mp4 切点.txt
正数＝比清单上的时间晚。溶接应该是负数（歌词前就完成）；连续平移、闪回里的数字会偏大，要看画面判断。"""
import cv2,numpy as np,sys
f,cf=sys.argv[1:3];v=cv2.VideoCapture(f);C=[float(l.split('#')[0]) for l in open(cf) if l.split('#')[0].strip()]
for c in C:
    s=max(0,round(c*24)-10);v.set(1,s);p=None;D=[]
    for i in range(24):
        ok,g=v.read()
        if not ok:break
        g=cv2.resize(g,(96,54),interpolation=3).astype('f4')
        if p is not None:D.append((float(abs(g-p).mean()),s+i))
        p=g
    m=sorted(D)[::-1][:2];md=np.median([d for d,_ in D]);print(f'{c:7.2f}  真正换画 {m[0][1]/24:7.2f} ({(m[0][1]/24-c)*1000:+5.0f}ms) 强度{m[0][0]:.0f}/{md:.1f}  次 {m[1][1]/24:.2f}')
