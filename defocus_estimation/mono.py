"""Single-frame inference (no reference, no depth, no internet).
The model estimates defocus amount in 1024px image coordinates; no subject semantics.
"""
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import cv2 as cv
torch.set_num_threads(2)
def conv(ci,co,stride=1):
 return nn.Sequential(nn.Conv2d(ci,co,3,stride,1,bias=False),nn.BatchNorm2d(co),nn.SiLU(inplace=True))
class Unit(nn.Module):
 def __init__(self,d):
  super().__init__()
  self.c=nn.Sequential(conv(d,d),nn.Conv2d(d,d,3,padding=1,bias=False),nn.BatchNorm2d(d))
 def forward(self,x):return F.silu(x+self.c(x))
class MeasureNet(nn.Module):
 def __init__(self,physics=True):
  super().__init__()
  self.physics=physics
  self.start=nn.Sequential(conv(48 if physics else 16,48),Unit(48))
  self.s2=nn.Sequential(conv(48,64,2),Unit(64),Unit(64))
  self.s3=nn.Sequential(conv(64,96,2),Unit(96),Unit(96))
  self.s4=nn.Sequential(conv(96,128,2),Unit(128),Unit(128))
  self.u3=nn.Sequential(conv(128+96,96),Unit(96))
  self.u2=nn.Sequential(conv(96+64,64),Unit(64))
  self.tail=nn.Sequential(conv(64+48,48),Unit(48),nn.Conv2d(48,2,1))
 def forward(self,x):
  x=x.float()/255.
  if self.physics:
   y=F.avg_pool2d(x,3,1,1,count_include_pad=False)
   z=F.avg_pool2d(y,7,1,3,count_include_pad=False)
   x=torch.cat([x-.5,torch.asinh((x-y)*125)*.5,torch.asinh((y-z)*40)*.5],1)
  else:x=x-.5
  a=self.start(F.pixel_unshuffle(x,4))
  b=self.s2(a)
  c=self.s3(b)
  d=self.s4(c)
  def skip(x,y):return torch.cat((F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False),y),1)
  out=self.tail(skip(self.u2(skip(self.u3(skip(d,c)),b)),a)).float()
  return F.softplus(out[:,0]).clamp(max=3.55),F.softplus(out[:,1])+.02
def model_from_file(p,device):
 state=torch.load(str(p),map_location='cpu',weights_only=True)
 model=MeasureNet(state['physics'])
 model.load_state_dict(state['model'])
 return model.to(device).eval()
@torch.inference_mode()
def predict_frame(model,frame,tta=False):
 n,w=frame.shape
 device=next(model.parameters()).device
 x=torch.as_tensor(np.ascontiguousarray(frame),device=device).view(1,1,n,w).float()
 margins=32
 pad=(margins,margins+(-w)%32,margins,margins+(-n)%32)
 x=F.pad(x,pad,mode='reflect')
 estimates=[]
 for rot in range(4 if tta else 1):
  log,err=model(torch.rot90(x,rot,(2,3)))
  output=torch.stack([log,err],1)
  estimates.append(torch.rot90(output,-rot,(2,3)))
 value=torch.stack(estimates).mean(0)[0,:,margins//4:margins//4+(n+3)//4,margins//4:margins//4+(w+3)//4]
 return value[0].expm1().cpu().numpy(),value[1].cpu().numpy()
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser()
 parser.add_argument('image',type=Path)
 parser.add_argument('--weights',type=Path,default=Path(__file__).parent/'models'/'mono_mix.pt')
 parser.add_argument('--out',type=Path,required=True)
 parser.add_argument('--mask',type=Path,default=None)
 parser.add_argument('--tta',action='store_true')
 args=parser.parse_args()
 data=cv.imdecode(np.fromfile(args.image,np.uint8),cv.IMREAD_GRAYSCALE)
 if data is None or data.shape!=(1024,1024):raise ValueError('Use a 1024 by 1024 image')
 model=model_from_file(args.weights,'cuda' if torch.cuda.is_available() else 'cpu')
 v,e=predict_frame(model,data,args.tta)
 out=args.out
 out.mkdir(parents=True,exist_ok=True)
 arr=cv.resize(v,(1024,1024)).clip(0,26)
 if args.mask:
  mask=cv.imdecode(np.fromfile(args.mask,np.uint8),0)
  if mask.shape!=data.shape:raise ValueError('Mismatched image and mask')
  arr*=mask>127
 for label,value in [('sigma256',np.rint(arr*256).astype('uint16')),('gray',np.rint(arr*255/16).clip(0,255).astype('uint8')),('support',np.rint(255*np.exp(-cv.resize(e,(1024,1024))*2)).astype('uint8'))]:
  cv.imencode('.png',value)[1].tofile(out/(args.image.stem+'_'+label+'.png'))
