import numpy as np
import cv2
from .models import model
from .contact import Digits,solve
norm=np.linalg.norm
def unit(v):
    return v/max(1e-5,norm(v))
def scale(p):
    return max(5.,norm((p[11]+p[12]-p[23]-p[24])*.5),norm(p[11]-p[12])*1.1)
def points(ls,w,h):
    return np.array([(k.x*w,k.y*h,k.z*w) for k in ls],np.float32)
def infer(mp,pose,hand,rgb,t,limit,rescue):
    h,w=rgb.shape[:2]
    image=mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb))
    r=pose.detect_for_video(image,t)
    people=[]
    for i,ls in enumerate(r.pose_landmarks):
        p=points(ls,w,h)
        p[:,2]-=p[23:25,2].mean()
        conf=np.array([k.visibility for k in ls])
        mask=r.segmentation_masks[i].numpy_view().reshape(h,w).copy() if r.segmentation_masks else None
        people.append((p,conf,mask,{}))
    if len(people)<limit and limit>1 and rescue:
        # Re-run on overlapping halves for small side-by-side figures.
        for x0,x1 in [(0,int(.58*w)),(int(.42*w),w)]:
            if len(people)>=limit: break
            crop=mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb[:,x0:x1]))
            rr=rescue.detect(crop)
            for idx,ls in enumerate(rr.pose_landmarks):
                p=points(ls,x1-x0,h)
                p[:,0]+=x0
                p[:,2]-=p[23:25,2].mean()
                if any(norm((p[23:25]-old[23:25]).mean(0)[:2])<.55*scale(old) for old,*_ in people): continue
                m=None
                if rr.segmentation_masks:
                    m=np.zeros((h,w),np.float32)
                    m[:,x0:x1]=rr.segmentation_masks[idx].numpy_view().reshape(h,x1-x0)
                people.append((p,np.array([k.visibility for k in ls]),m,{}))
                if len(people)>=limit: break
    if hand and people:
        hands=[points(x,w,h) for x in hand.detect_for_video(image,t).hand_landmarks]
        used=set()
        pairs=sorted((norm(q[0,:2]-p[j,:2])/scale(p),i,j,k) for i,(p,*_) in enumerate(people) for j in (15,16) for k,q in enumerate(hands))
        for d,i,j,k in pairs:
            p,_,_,m=people[i]
            if d<.32 and k not in used and j not in m:
                q=hands[k].copy()
                q[:,2]+=p[j,2]-q[0,2]
                m[j]=q
                used.add(k)
    return people
class Tracks:
    def __init__(self): self.live={}
    def update(self,people,limit,smooth,hold):
        live=self.live
        indices=[11,12,23,24,13,14,25,26]
        costs=[]
        for k,(old,v,age,*_) in live.items():
            for i,(p,*_) in enumerate(people):
                cost=np.median(norm((p-old-v*(age+1))[indices,:2],axis=1))/scale(old)
                costs.append((cost,k,i))
        match={}
        for d,k,i in sorted(costs):
            if d<1.15 and k not in match and i not in match.values(): match[k]=i
        for k in list(live):
            if k not in match:
                live[k][2]+=1
                if live[k][2]>hold: del live[k]
        for i in sorted(range(len(people)),key=lambda i:people[i][0][23:25,0].mean()):
            if i in match.values(): continue
            free=next((k for k in range(limit) if k not in live and k not in match),None)
            if free is not None: match[free]=i
        for k,i in match.items():
            p,conf,mask,hands=people[i]
            vel=np.zeros_like(p)
            if k in live:
                old,v,age,_,prev=live[k]
                motion=norm(p-old,axis=1)/scale(old)
                alpha=1-smooth*np.exp(-motion*6)
                alpha*=np.where(conf<.25,.35,1.)
                p=old+(p-old)*alpha[:,None]
                vel=.6*(p-old)/(age+1)+.4*v
                for j in (hands.keys() & prev.keys()) - {100,101}:
                    hands[j]=p[j]+(hands[j]-p[j])*(1-.45*smooth)+(prev[j]-old[j])*.45*smooth
            live[k]=[p,vel,0,mask,hands]
        return live

def bones(p,hands):
    s=scale(p)
    sh=(p[11]+p[12])/2
    hip=(p[23]+p[24])/2
    up=unit(sh-hip)
    axis=unit(p[12]-p[11])
    head=(p[7]+p[8])*.5
    yield sh,head,.105*s,.115*s
    yield head-.105*s*up,head+.09*s*up,.181*s,.195*s
    yield head,head+unit(p[0]-head)*.185*s,.079*s,.035*s
    for j in (0,1):
        a,b,c=p[11+j],p[13+j],p[15+j]
        d,e,f=p[23+j],p[25+j],p[27+j]
        yield sh,a,.175*s,.139*s
        yield hip,d,.205*s,.158*s
        yield a,b,.13*s,.09*s
        yield b,c,.095*s,.055*s
        yield d,e,.162*s,.105*s
        yield e,e+.34*(f-e),.105*s,.111*s
        yield e+.34*(f-e),f,.111*s,.067*s
        heel,toe=p[29+j],p[31+j]
        tip=heel+.78*(toe-heel)
        yield f,heel,.069*s,.08*s
        yield heel,tip,.082*s,.085*s
        across=unit(np.cross(unit(toe-heel),up))
        if norm(across)<.1: across=axis
        for i in range(5):
            if 100+j in hands:
                roots,mids,ends=hands[100+j]
                yield tip,roots[i],s*.034,s*.017
                yield roots[i],mids[i],s*(.018-.001*i),s*(.016-.001*i)
                yield mids[i],ends[i],s*(.016-.001*i),s*(.014-.001*i)
                continue
            off=across*(i-2)*s*.033*(-1 if j else 1)
            yield tip+off*.86,toe+off-(toe-heel)*(.025*i),s*(.021-.001*i),s*(.018-.001*i)
        if 15+j in hands:
            q=hands[15+j]
            yield c,q[0],.054*s,.049*s
            for start in (1,5,9,13,17):
                yield q[0],q[start],.043*s,.024*s
                for i in range(start,start+3):
                    yield q[i],q[i+1],s*(.019-.002*(i-start)),s*(.017-.002*(i-start))
        else:
            end=(p[17+j]+p[19+j])*.5
            palm=c+.56*(end-c)
            yield c,palm,.055*s,.06*s
            yield palm,p[21+j],.026*s,.016*s
            for i in range(4):
                target=p[17+j]+(p[19+j]-p[17+j])*i/3
                yield palm+(target-end)*.75,target,.019*s,.014*s
    for t in np.linspace(0,1,28):
        mid=hip*(1-t)+sh*t
        width=(p[24]-p[23])*(1-t)+(p[12]-p[11])*t
        r=s*(.196-.039*np.sin(np.pi*t)+.022*t)
        yield mid-width*.29,mid+width*.29,r,r

def surface(p,hands,h,w,parts=None):
    # Orthographic variable-radius swept spheres. Compute front and back
    # intersections by solving the quadratic envelope along each segment.
    front=np.full((h,w),np.inf,np.float32)
    back=-front.copy()
    for a,b,ra,rb in (bones(p,hands) if parts is None else parts):
        r=max(ra,rb)+1
        x,y=np.maximum(0,np.floor(np.minimum(a,b)[:2]-r).astype(int))
        X,Y=np.minimum([w,h],np.ceil(np.maximum(a,b)[:2]+r).astype(int))
        if X<=x or Y<=y: continue
        u=np.arange(x,X,dtype=np.float32)-a[0]
        v=np.arange(y,Y,dtype=np.float32)[:,None]-a[1]
        dx,dy,dz=b-a
        dr=rb-ra
        A=dx*dx+dy*dy-dr*dr
        B=u*dx+v*dy+ra*dr
        C=ra*ra-u*u-v*v
        lo,hi=front[y:Y,x:X],back[y:Y,x:X]
        if A>1e-5:
            mid=B/A
            delta=dz*np.sqrt(np.maximum(0,(C+B*mid)/(A*(A+dz*dz))))
            ts=(np.clip(mid-delta,0,1),np.clip(mid+delta,0,1))
        else: ts=(0.,1.)
        for t in ts:
            r2=C+t*(2*B-A*t)
            z=a[2]+t*dz
            depth=np.sqrt(np.maximum(r2,0))
            np.minimum(lo,z-depth,out=lo,where=r2>=0)
            np.maximum(hi,z+depth,out=hi,where=r2>=0)
    return front,back

def render(rgb,live,mode,scene,palette,order,subject,prior=None,gap=.25,ordered=False):
    h,w=rgb.shape[:2]
    ids=np.zeros((h,w),np.uint8)
    mask=np.zeros_like(ids)
    for k,(p,v,age,m,hands) in live.items():
        if m is not None and (subject==0 or k+1==subject):
            mask[m>.5]=255
    if mode=='2D Mask': return np.repeat(mask[:,:,None],3,axis=2)
    if mode=='ID': out=np.zeros_like(rgb)
    elif scene=='Original':
        hole=cv2.dilate(mask,np.ones((7,7),np.uint8))
        out=cv2.inpaint(rgb,hole,3,cv2.INPAINT_TELEA) if hole.any() else rgb.copy()
    else:
        light=np.interp(np.arange(h)/h,[0,.58,.75,1],[177,226,218,187]).astype(np.uint8)
        out=np.broadcast_to(light[:,None,None],rgb.shape).copy()
        for p,*_ in live.values():
            for foot in p[29:31]:
                r=max(2,int(scale(p)*.25))
                cv2.ellipse(out,(int(foot[0]),int(foot[1]+.08*scale(p))),(r,max(1,r//5)),0,0,360,(158,158,158),-1,cv2.LINE_AA)
    zbuf=np.full((h,w),np.inf,np.float32)
    groups={k:list(bones(live[k][0],live[k][4])) for k in order}
    shifts,_=solve(groups,order,{} if prior is None else prior,gap,ordered) if len(order)>1 else ({k:0. for k in order},0)
    for k in order:
        p,_,age,m,hands=live[k]
        near,back=surface(p,hands,h,w,groups[k])
        valid=np.isfinite(near)
        if not valid.any(): continue
        near+=shifts[k]
        select=valid & (near<zbuf)
        zbuf[select]=near[select]
        ids[select]=k+1
        if mode=='ID':
            out[select]=palette[k]
            continue
        depth=np.where(valid,near,0)
        sigma=max(.65,min(4.,scale(p)*.022))
        depth=cv2.GaussianBlur(depth,(0,0),sigma)/np.maximum(.0001,cv2.GaussianBlur(valid.astype(np.float32),(0,0),sigma))
        dx=cv2.Sobel(depth,cv2.CV_32F,1,0,ksize=3,scale=.125)
        dy=cv2.Sobel(depth,cv2.CV_32F,0,1,ksize=3,scale=.125)
        light=(.78-.39*dx-.48*dy)/np.sqrt(1+dx*dx+dy*dy)
        shade=.46+.54*np.clip(light,0,1)
        base=np.array([255]*3 if mode=='White' else palette[k])
        out[select]=np.clip(shade[select,None]*base,0,255).astype(np.uint8)
    return out

def process(images,mode,scene,people,colors,depth_order,quality,smoothing,hold,mask_id,fps,strict,contact_gap=.25,track_toes=True):
    import mediapipe as mp
    import torch
    from contextlib import ExitStack
    vision=mp.tasks.vision
    if images.ndim!=4 or images.shape[-1]!=3 or len(images)==0: raise ValueError('需要非空 IMAGE [B,H,W,3]')
    palette=[tuple(bytes.fromhex(x.strip().lstrip('#'))) for x in colors.split(',')]
    if any(len(c)!=3 for c in palette) or len(set(palette))<people or len(set(palette))!=len(palette) or (0,0,0) in palette: raise ValueError('请为每人提供不同的非黑色 RRGGBB 色值，以英文逗号分隔')
    manual=[int(x.strip())-1 for x in depth_order.split(',') if x.strip()]
    if manual and sorted(manual)!=list(range(people)): raise ValueError('前后顺序需包含 1 至人数上限的所有编号，例如 2,1')
    if mask_id>people: raise ValueError('遮罩编号超过人数上限')
    tracker=Tracks()
    digits=Digits()
    prior={}
    sizes={}
    last=None
    result=torch.empty(images.shape,dtype=torch.float32,device='cpu')
    try:
        from comfy.utils import ProgressBar
        bar=ProgressBar(len(images))
    except ImportError: bar=None
    with ExitStack() as ctx:
        def base(key): return mp.tasks.BaseOptions(model_asset_buffer=model(key))
        video=vision.RunningMode.VIDEO
        pose=ctx.enter_context(vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=base('pose_landmarker_lite' if quality=='Fast' else 'pose_landmarker_full'),running_mode=video,num_poses=people,output_segmentation_masks=scene=='Original' or mode=='2D Mask',min_pose_detection_confidence=.4,min_pose_presence_confidence=.4)))
        rescue=None
        if people>1:
            rescue=ctx.enter_context(vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=base('pose_landmarker_lite' if quality=='Fast' else 'pose_landmarker_full'),num_poses=people,output_segmentation_masks=scene=='Original' or mode=='2D Mask',min_pose_detection_confidence=.35,min_pose_presence_confidence=.4)))
        hand=None
        if quality=='Detail' and mode!='2D Mask':
            hand=ctx.enter_context(vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=base('hand_landmarker'),running_mode=video,num_hands=people*2,min_hand_detection_confidence=.4)))
        missing=[]
        for i,frame in enumerate(images):
            rgb=(frame.detach().cpu().numpy().clip(0,1)*255+.5).astype(np.uint8)
            thumb=cv2.resize(rgb,(48,32)).astype(np.float32)
            if last is not None and np.abs(thumb-last).mean()>68:
                tracker=Tracks()
                sizes.clear()
                digits=Digits()
                prior.clear()
            last=thumb
            detections=infer(mp,pose,hand,rgb,round(i*1000/fps),people,rescue)
            live=tracker.update(detections,people,smoothing,hold)
            if len(detections)<people or any(row[2] for row in live.values()):
                missing.append(i)
                if strict: raise ValueError(f'第 {i+1} 帧未稳定检测到指定的 {people} 人，已停止。')
            for k,row in live.items():
                s=scale(row[0])
                sizes[k]=.9*sizes.get(k,s)+.1*s
            order=[k for k in manual if k in live] if manual else sorted(live,key=lambda k:-sizes[k])
            if track_toes and mode!="2D Mask": digits.update(rgb,live,scale)
            a=render(rgb,live,mode,scene,palette,order,mask_id if mode=='2D Mask' else 0,prior,contact_gap,bool(manual))
            result[i].numpy()[:]=a.astype(np.float32)/255
            if bar: bar.update(1)
        if track_toes: print("[FrameFigure] 末镜头通过光流检查的趾端点 / 候选点", digits.accepted,digits.total)
        if missing: print('[FrameFigure] 检测不足或跟踪暂缺帧数',len(missing),'前20帧索引',missing[:20])
    return (result,)
