"""Image-space finish. No pose or collision data is inferred here."""
import numpy as np
import cv2

def finish(rgb,red,white,mode,ids=None):
    f=rgb.astype(np.float32)
    r,g,b=cv2.split(f)
    if ids is None:
        # Green-screen red / warm-white articulated studio dolls only.
        fg=np.clip((np.maximum(r,b)-g+9)/14,0,1)
        a=fg*np.clip((r-np.maximum(g,b)-9)/19,0,1)
        c=fg-a
    else:
        a=ids[:,:,0].astype(np.float32)/255
        c=(1-a)*ids[:,:,1].astype(np.float32)/255
    if mode=='ID':
        y=np.zeros_like(rgb)
        y[a>.5]=red
        y[c>.5]=white
        return y
    y=f.copy()
    gray=cv2.cvtColor(f,cv2.COLOR_RGB2GRAY)
    for alpha,base,level in [(a,red,107.),(c,white,211.)]:
        lum=gray/level
        if ids is not None:
            lum=gray/155.
        shaded=np.clip(lum,.18,1.28)
        spec=np.clip((lum-.92)*.78,0,.68)
        for i in range(3):
            material=(255 if mode=='White' else base[i])*shaded
            layer=material+(255-material)*spec
            y[:,:,i]+=alpha*(layer-f[:,:,i])
    return np.clip(y,0,255).astype(np.uint8)

class StudioFinish:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'images':('IMAGE',),'first':('STRING',{'default':'355FC4'}),'second':('STRING',{'default':'EFE8D9'}),'mode':(['Color','White','ID'],)},'optional':{'id_mattes':('IMAGE',)}}
    FUNCTION='run'
    CATEGORY='video/FrameFigure'
    RETURN_TYPES=('IMAGE',)
    def run(self,images,first,second,mode,id_mattes=None):
        import torch
        colors=[tuple(bytes.fromhex(v.strip().lstrip('#'))) for v in (first,second)]
        if any(len(c)!=3 for c in colors): raise ValueError('需要两组 RRGGBB 颜色')
        if id_mattes is not None and id_mattes.shape!=images.shape: raise ValueError('遮罩和源视频必须具有相同帧数和尺寸')
        out=torch.empty(images.shape,dtype=torch.float32,device='cpu')
        def u8(t): return (t.detach().cpu().numpy().clip(0,1)*255+.5).astype(np.uint8)
        for i,frame in enumerate(images):
            im=finish(u8(frame),*colors,mode,None if id_mattes is None else u8(id_mattes[i]))
            out[i].numpy()[:]=im.astype(np.float32)/255
        return (out,)
