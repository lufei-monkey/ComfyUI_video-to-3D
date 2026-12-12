import numpy as np
import cv2
from .figure import points,surface
from .contact import solve
from .models import model

def phalanges(q):
    size=np.linalg.norm(q[9]-q[0])
    # Palm fan, separated knuckles and two or three finger segments.
    for root in (1,5,9,13,17):
        yield q[0],q[root],.27*size,.14*size
        for j in range(3):
            a,b=q[root+j:root+j+2]
            r=size*(.115-.012*j)*(.87 if root==17 else 1)
            yield a+.075*(b-a),b-.075*(b-a),r,r*.91
            yield a,a,.94*r,.94*r
    for t in np.linspace(.15,.92,9):
        yield q[0]*(1-t)+q[5]*t,q[0]*(1-t)+q[17]*t,size*.169,size*.155

class HandShot:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'images':('IMAGE',),'fps':('FLOAT',{'default':30.,'min':1.,'max':240.}),'gap':('FLOAT',{'default':.25,'min':0.,'max':20.}),'strict_pair':('BOOLEAN',{'default':True})}}
    RETURN_TYPES=('IMAGE',)
    FUNCTION='run'
    CATEGORY='video/FrameFigure'
    def run(self,images,fps,gap,strict_pair):
        import mediapipe as mp
        import torch
        v=mp.tasks.vision
        prev={}
        prior={}
        output=torch.empty(images.shape,dtype=torch.float32,device='cpu')
        options=v.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_buffer=model('hand_landmarker')),running_mode=v.RunningMode.VIDEO,num_hands=2,min_hand_detection_confidence=.15,min_hand_presence_confidence=.2)
        with v.HandLandmarker.create_from_options(options) as tracker:
            for i,f in enumerate(images):
                rgb=(f.detach().cpu().numpy().clip(0,1)*255+.5).astype(np.uint8)
                h,w=rgb.shape[:2]
                det=tracker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb)),round(i*1000/fps))
                qs=sorted([points(x,w,h) for x in det.hand_landmarks],key=lambda q:q[0,0])
                if strict_pair and len(qs)!=2: raise ValueError(f'第 {i+1} 帧未检测到双手，停止输出')
                current={}
                for q in qs:
                    free=[k for k in (0,1) if k not in current]
                    k=min(free,key=lambda k:np.linalg.norm(q[0]-prev[k][0]) if k in prev else w*2)
                    if k in prev and np.linalg.norm(prev[k][0]-q[0])<.1*w:
                        q=.76*q+.24*prev[k]
                    current[k]=q
                prev=current
                groups={k:list(phalanges(q)) for k,q in current.items()}
                shifts,_=solve(groups,sorted(groups),prior,gap)
                zbuf=np.full((h,w),np.inf,np.float32)
                out=np.full((h,w,3),.19,np.float32)
                for k,parts in groups.items():
                    z,_=surface(None,None,h,w,parts)
                    z+=shifts[k]
                    visible=z<zbuf
                    zbuf[visible]=z[visible]
                    valid=np.isfinite(z)
                    depth=np.where(valid,z,0)
                    depth=cv2.GaussianBlur(depth,(5,5),1)/np.maximum(.0001,cv2.GaussianBlur(valid.astype(np.float32),(5,5),1))
                    dy,dx=np.gradient(depth)
                    intensity=np.clip((.8-.35*dx-.5*dy)/np.sqrt(1+dx*dx+dy*dy),0,1)
                    color=np.array([[.72,.23,.19],[.94,.92,.9]][k])
                    out[visible]=np.clip((.39+.61*intensity[visible,None])*color+.15*intensity[visible,None]**24,0,1)
                output[i].numpy()[:]=out
        return (output,)
