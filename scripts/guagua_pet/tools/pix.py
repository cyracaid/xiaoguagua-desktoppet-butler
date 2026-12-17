import glob,os,numpy as np,cv2
from PIL import Image
from scipy import ndimage as ndi
fs=sorted(glob.glob('full/*.png'))
N=len(fs); S=66
imgs=[];masks=[]
for f in fs:
    im=np.array(Image.open(f).convert('RGB'));m=np.array(Image.open(f.replace('full','mask')).convert('L'))
    b=(m>70)
    b=ndi.binary_opening(b,iterations=2); b=ndi.binary_closing(b,iterations=3)
    lab,n=ndi.label(b)
    if n>1:
        sz=ndi.sum(b,lab,range(1,n+1)); b=lab==(1+int(np.argmax(sz)))
    b=ndi.binary_fill_holes(b)
    imgs.append(im);masks.append(b)
bb=[]
for b in masks:
    ys,xs=np.where(b); bb.append((xs.min(),xs.max(),ys.min(),ys.max()))
bb=np.array(bb,float)
def smooth(a,k): 
    return ndi.uniform_filter1d(a,k,mode='nearest')
w=bb[:,1]-bb[:,0]; w=np.clip(w,60,None)
ws=smooth(w,31)  # ~2s
h=np.clip(bb[:,3]-bb[:,2],40,None)
scale=np.clip(50.0/ws,0.05,1.0)
scale=np.minimum(scale,smooth(58.0/h,5))
scale=smooth(scale,9)
cx=smooth((bb[:,0]+bb[:,1])/2,9)
bot=smooth(bb[:,3],5)
out=[]
for i in range(N):
    sc=scale[i]
    # work at 4x oversample then area-downsample to S
    O=S*4; s4=sc*4
    M=np.float32([[s4,0,O/2-cx[i]*s4],[0,s4,(O-4*2)-bot[i]*s4]])
    rgb=cv2.warpAffine(imgs[i],M,(O,O),flags=cv2.INTER_AREA)
    a=cv2.warpAffine(masks[i].astype(np.float32),M,(O,O),flags=cv2.INTER_AREA)
    pre=rgb.astype(np.float32)*a[...,None]
    pre=cv2.resize(pre,(S,S),interpolation=cv2.INTER_AREA); a=cv2.resize(a,(S,S),interpolation=cv2.INTER_AREA)
    col=pre/np.maximum(a[...,None],1e-3)
    out.append((col,a))
arr=np.array([np.dstack([c,a[...,None]*255]) for c,a in out],np.float32)
area=np.array([ (x[...,3]>127).sum() for x in arr],float)
med=ndi.median_filter(area,size=15,mode='nearest')
bad=(area<0.88*med)|(area>1.2*med)
bad=ndi.binary_dilation(bad,iterations=2)
print('bad',np.where(bad)[0])
good=np.where(~bad)[0]
for i in np.where(bad)[0]:
    lo=good[good<i]; hi=good[good>i]
    if len(lo) and len(hi):
        l,h2=lo[-1],hi[0]; t=(i-l)/(h2-l); arr[i]=arr[l] if t<0.5 else arr[h2]
    else: arr[i]=arr[lo[-1] if len(lo) else hi[0]]
np.save('raw_sprites.npy',arr)
print(N,scale.min(),scale.max())
