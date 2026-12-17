import numpy as np,cv2
from PIL import Image
from scipy import ndimage as ndi
R=np.load('raw_sprites.npy'); N=R.shape[0]
rgb=R[...,:3]; a=R[...,3]/255
solid=a>0.5
# soften: warm tint, compress contrast toward cream, lift dark
x=rgb/255.0
lum=x.mean(-1,keepdims=True)
x=0.85*x+0.15*lum            # desaturate a bit
x=x*np.array([1.0,0.93,0.80])+np.array([0.04,0.02,0.0])  # warm cream
x=np.clip((x-0.5)*0.88+0.5+0.02,0,1)
lab=cv2.cvtColor((x*255).astype(np.uint8).reshape(-1,1,3),cv2.COLOR_RGB2LAB).reshape(N,66,66,3)
pts=lab[solid].astype(np.float32)
idx=np.random.RandomState(0).choice(len(pts),min(60000,len(pts)),replace=False)
crit=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,0.5)
K=26
_,_,cent=cv2.kmeans(pts[idx],K,None,crit,3,cv2.KMEANS_PP_CENTERS)
cent=cent.astype(np.uint8)
pal=cv2.cvtColor(cent.reshape(-1,1,3),cv2.COLOR_LAB2RGB).reshape(-1,3)
d=((lab[...,None,:].astype(np.float32)-cent[None,None,None].astype(np.float32))**2).sum(-1)
q=pal[d.argmin(-1)]
res=np.zeros((N,66,66,4),np.uint8)
brown=np.array([150,108,86],np.float32)
for i in range(N):
    m=solid[i]
    er=ndi.binary_erosion(m,iterations=1)
    edge=m&~er
    c=q[i].astype(np.float32)
    c[edge]=c[edge]*0.62+brown*0.38
    res[i,...,:3]=np.clip(c,0,255).astype(np.uint8); res[i,...,3]=m*255
np.save('styled.npy',res)
# contact sheet every 3rd frame
sel=list(range(0,N,3)); cols=14; sc=3
bg=(236,236,236,255)
sh=Image.new('RGBA',(cols*66*sc//1,((len(sel)+cols-1)//cols)*66*sc),bg)
for k,i in enumerate(sel):
    t=Image.fromarray(res[i]).resize((66*sc,66*sc),Image.NEAREST)
    sh.paste(t,((k%cols)*66*sc,(k//cols)*66*sc),t)
sh.convert('RGB').save('styled_sheet.png'); print(sh.size,len(sel))
