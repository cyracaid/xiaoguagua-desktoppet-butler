import json,numpy as np,cv2
from PIL import Image
A=__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','assets')+'/'
def frame(png,lay,name,i):
    d=json.load(open(A+lay))['animations'][name]; im=Image.open(A+png).convert('RGBA')
    return np.array(im.crop((i*66,d['row']*66,i*66+66,d['row']*66+66))).astype(np.float32)
P='round-pixel-cat/smooth-actions/'
F=frame(P+'round-cat-sprites-10.png',P+'sprite-layout.json','idle',0)
S=frame(P+'round-cat-sprites-10.png',P+'sprite-layout.json','walk',0)
def bbox(f):
    ys,xs=np.where(f[...,3]>127); return xs.min(),xs.max(),ys.min(),ys.max()
print('F',bbox(F),'S',bbox(S))
# print alpha width per row for F top rows to locate head/shoulder
for r in range(4,34,2):
    xs=np.where(F[r,:,3]>127)[0]; print(r,(xs.min(),xs.max()) if len(xs) else None)

U=8
def up(f): return cv2.resize(f,(66*U,66*U),interpolation=cv2.INTER_CUBIC)
def prem(f): a=f[...,3:4]/255.; return np.dstack([f[...,:3]*a,f[...,3:4]])
def bb_of(f,r0,r1,c0,c1):
    a=f[r0:r1,c0:c1,3]>127; ys,xs=np.where(a); return (xs.min()+c0,xs.max()+c0+1,ys.min()+r0,ys.max()+r0+1)
bodyF=F.copy(); bodyF[:23,22:51,3]=0
bodyS=S.copy(); bodyS[17:39,0:19,3]=0
bF=bb_of(bodyF,0,66,0,66); bS=bb_of(bodyS,0,66,0,66)
headF=F.copy(); m=np.zeros((66,66),np.float32); yy,xx=np.mgrid[:66,:66]
m=(((xx-36.5)/12.5)**2+((yy-15.5)/11.0)**2<=1)*(yy<27)
headF[...,3]*=m
headS=S.copy(); mS=(((xx-13)/10.5)**2+((yy-28)/10.5)**2<=1)&(xx<23); headS[...,3]*=mS
hF=bb_of(headF,0,66,0,66); hS=bb_of(headS,0,66,0,66)
print(bF,bS,hF,hS)
def affine_to(img,src_bb,dst_bb):
    sx=(dst_bb[1]-dst_bb[0])/(src_bb[1]-src_bb[0]); sy=(dst_bb[3]-dst_bb[2])/(src_bb[3]-src_bb[2])
    M=np.float32([[sx,0,(dst_bb[0]-src_bb[0]*sx)*U],[0,sy,(dst_bb[2]-src_bb[2]*sy)*U]])
    M[0,0]=sx;M[1,1]=sy
    # work in upscaled coords: x' = sx*x + tx*U
    Mu=np.float32([[sx,0,(dst_bb[0]-src_bb[0]*sx)*U],[0,sy,(dst_bb[2]-src_bb[2]*sy)*U]])
    return cv2.warpAffine(cv2.resize(prem(img),(66*U,66*U),interpolation=cv2.INTER_LINEAR),Mu,(66*U,66*U),flags=cv2.INTER_LINEAR)
lerp=lambda a,b,t: tuple(x+(y-x)*t for x,y in zip(a,b))
ss=lambda x: x*x*(3-2*x)
def build(t):
    s=ss(t)
    Bt=lerp(bF,bS,s)
    bf=affine_to(bodyF,bF,Bt); bs=affine_to(bodyS,bS,Bt)
    body=(1-s)*bf+s*bs
    # head box
    cF=((hF[0]+hF[1])/2,(hF[2]+hF[3])/2); cS=((hS[0]+hS[1])/2,(hS[2]+hS[3])/2)
    wF,hFh=hF[1]-hF[0],hF[3]-hF[2]; wS,hSh=hS[1]-hS[0],hS[3]-hS[2]
    c=lerp(cF,cS,ss(min(1,t*1.15)))
    hh=hFh+(hSh-hFh)*t
    if t<.5:
        k=t/.5; src,sb=headF,hF; w=wF*(1-.45*k)
    else:
        k=(t-.5)/.5; src,sb=headS,hS; w=wS*(.55+.45*k)
    dst=(c[0]-w/2,c[0]+w/2,c[1]-hh/2,c[1]+hh/2)
    hd=affine_to(src,sb,dst)
    # composite head over body (premultiplied over)
    a=hd[...,3:4]/255.
    out=hd+body*(1-a)
    al=out[...,3:4]; col=out[...,:3]/np.maximum(al/255.,1e-3)
    o=np.dstack([np.clip(col,0,255),al]).astype(np.uint8)
    return cv2.resize(o,(66,66),interpolation=cv2.INTER_AREA)
ts=[.2,.4,.6,.8]
outs=[build(t) for t in ts]
row=np.hstack([F.astype(np.uint8)]+outs+[S.astype(np.uint8)])
Image.fromarray(row).resize((66*6*5,66*5),Image.NEAREST).save('turn3.png')
np.save('turn_frames.npy',np.array(outs))

# --- harden: alpha threshold + snap to source palette
src=np.concatenate([F[F[...,3]>127][:,:3],S[S[...,3]>127][:,:3]]).astype(np.float32)
crit=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,0.3)
_,_,pal=cv2.kmeans(src,28,None,crit,3,cv2.KMEANS_PP_CENTERS)
final=[]
for o in outs:
    o=o.copy(); a=o[...,3]>135
    c=o[...,:3].astype(np.float32)
    d=((c[:,:,None,:]-pal[None,None])**2).sum(-1)
    q=pal[d.argmin(-1)]
    o[...,:3]=np.where(a[...,None],q,0).astype(np.uint8); o[...,3]=a*255
    final.append(o)
np.save('turn_final.npy',np.array(final))
row=np.hstack([F.astype(np.uint8)]+final+[S.astype(np.uint8)])
Image.fromarray(row).resize((66*6*5,66*5),Image.NEAREST).save('turn3b.png')
