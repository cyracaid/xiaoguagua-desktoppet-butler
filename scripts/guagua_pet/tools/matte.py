import glob,os,numpy as np
from PIL import Image
from rembg import new_session, remove
s=new_session('u2net')
for f in sorted(glob.glob('full/*.png')):
    im=Image.open(f).convert('RGB')
    m=remove(im,session=s,only_mask=True)
    m.save('mask/'+os.path.basename(f))
print('done')
