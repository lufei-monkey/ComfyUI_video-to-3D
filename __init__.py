class FrameFigure:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{
            'images':('IMAGE',),
            'mode':(['Color','White','ID','2D Mask'],),
            'scene':(['Studio','Original'],),
            'people':('INT',{'default':2,'min':1,'max':8}),
            'colors':('STRING',{'default':'ED6255,388FE8,46BD89,F7BB43,A67EEA,39C4CD,F482BC,B1CD48'}),
            'depth_order':('STRING',{'default':''}),
            'quality':(['Detail','Fast'],),
            'smoothing':('FLOAT',{'default':.55,'min':0.,'max':.95,'step':.05}),
            'hold':('INT',{'default':2,'min':0,'max':12}),
            'mask_id':('INT',{'default':0,'min':0,'max':8}),
            'fps':('FLOAT',{'default':24.,'min':1.,'max':240.,'step':.001}),
            'strict':('BOOLEAN',{'default':False}),
            'contact_gap':('FLOAT',{'default':.25,'min':0.,'max':20.,'step':.05}),
            'track_toes':('BOOLEAN',{'default':True})}}
    RETURN_TYPES=('IMAGE',)
    RETURN_NAMES=('images',)
    FUNCTION='run'
    CATEGORY='video/FrameFigure'
    def run(self,**kwargs):
        from .figure import process
        return process(**kwargs)
NODE_CLASS_MAPPINGS={'FrameFigure3D':FrameFigure}
NODE_DISPLAY_NAME_MAPPINGS={'FrameFigure3D':'FrameFigure · 视频转 3D 人偶'}

from .finish import StudioFinish
NODE_CLASS_MAPPINGS['FrameFigureStudioFinish']=StudioFinish
NODE_DISPLAY_NAME_MAPPINGS['FrameFigureStudioFinish']='FrameFigure · 近景材质重着色（二维）'
from .hands import HandShot
NODE_CLASS_MAPPINGS['FrameFigureHandShot']=HandShot
NODE_DISPLAY_NAME_MAPPINGS['FrameFigureHandShot']='FrameFigure · 双手特写 3D（实验）'
