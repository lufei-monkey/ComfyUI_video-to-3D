"""Camera-space unilateral contact constraints and visible digit tracking."""
import cv2
import numpy as np

def cover(parts):
    # Cover each linear sweep by balls at subinterval midpoints. For any
    # center on the subinterval, triangle inequality bounds its entire ball.
    balls=[]
    for a,b,r,t in parts:
        length=float(np.linalg.norm(b-a))
        n=min(48,max(1,int(np.ceil(length/max(1.,min(r,t)*.55)))))
        f=(np.arange(n)+.5)/n
        c=a+(b-a)*f[:,None]
        radius=r+(t-r)*f+(length+abs(t-r))/(2*n)
        balls.append(np.column_stack((c,radius)))
    result=np.vstack(balls)
    if not np.isfinite(result).all(): raise ValueError('非有限碰撞体')
    return result

def intervals(a,b,gap):
    # Forbidden relative translations of b in depth for every projected pair.
    for start in range(0,len(a),96):
        x=a[start:start+96,None,:]
        d=(x[:,:,3]+b[:,3]+gap)**2-(x[:,:,0]-b[:,0])**2-(x[:,:,1]-b[:,1])**2
        i,j=np.nonzero(d>0)
        if len(i):
            z=x[i,0,2]-b[j,2]
            span=np.sqrt(d[i,j])
            yield z-span,z+span

def solve(groups,order,prior,gap=.25,ordered=False):
    active=[]
    shifts={}
    constraints=[]
    for k in order:
        b=cover(groups[k])
        bounds=[pair for a in active for pair in intervals(a,b,gap)]
        target=prior.get(k,0.)*.78
        if bounds:
            lo,hi=(np.concatenate(v) for v in zip(*bounds))
            if ordered:
                target=max(0.,float(hi.max())+.001)
            else:
                # Project onto the closest collision-free depth, retaining
                # local front/back relations if no collision is present.
                left=right=target
                for _ in range(len(lo)+1):
                    hit=(lo<=right)&(hi>=left)
                    if not hit.any(): break
                    l=min(left,float(lo[hit].min())-.001)
                    r=max(right,float(hi[hit].max())+.001)
                    if left==l and right==r: break
                    left,right=l,r
                target=min((right,left),key=lambda z:abs(z-target))
            if np.any((lo<target)&(target<hi)): raise RuntimeError('碰撞约束未收敛，停止输出')
            constraints.append(len(lo))
        shifts[k]=target
        b[:,2]+=target
        active.append(b)
    prior.clear()
    prior.update(shifts)
    return shifts,sum(constraints)

class Digits:
    def __init__(self):
        self.prev=None
        self.state={}
        self.accepted=0
        self.total=0
    def update(self,rgb,live,scale):
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        state={}
        for k,(p,_,age,mask,hands) in live.items():
            s=scale(p)
            for j in (0,1):
                heel,tip=p[29+j],p[31+j]
                axis=tip-heel
                length=np.linalg.norm(axis[:2])
                if length<32 or age or s<85: continue
                side=np.array([-axis[1],axis[0],0])/length*(1 if j else -1)
                aim=np.stack([tip+side*(i-2)*s*.033-axis*.025*i for i in range(5)])
                if np.any(aim[:,:2]<7) or np.any(aim[:,:2]>np.array(gray.shape[::-1])-8): continue
                key=(k,j)
                ends=aim.copy()
                if key in self.state:
                    last,oldbase=self.state[key]
                    pts=np.ascontiguousarray(last[:,:2],np.float32)
                    size=int(np.clip(s*.026,3,11))|1
                    opts=dict(winSize=(size,size),maxLevel=2,minEigThreshold=.0002)
                    q,ok,err=cv2.calcOpticalFlowPyrLK(self.prev,gray,pts,None,**opts)
                    rev,back,_=cv2.calcOpticalFlowPyrLK(gray,self.prev,q,None,**opts)
                    good=(ok[:,0]>0)&(back[:,0]>0)&(err[:,0]<19)&(np.linalg.norm(rev-pts,axis=1)<1.2)&(np.linalg.norm(q-aim[:,:2],axis=1)<.105*s)
                    # Reject lateral swaps between adjacent toes.
                    good &= np.abs((q-aim[:,:2])@side[:2])<.022*s
                    ends[good,:2]=q[good]*.9+aim[good,:2]*.1
                    self.accepted+=int(good.sum())
                    self.total+=5
                roots=aim-.22*axis
                mids=(roots+ends)/2
                mids[:,2]-=np.linalg.norm(ends[:,:2]-aim[:,:2],axis=1)*.2
                hands[100+j]=(roots,mids,ends)
                state[key]=(ends,aim)
        self.state=state
        self.prev=gray
