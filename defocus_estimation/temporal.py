"""Temporal defocus estimates for a focus sweep in acquisition order."""
from functools import lru_cache
import argparse
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d

def resize(x,n,method=None):
 if isinstance(n,int):n=(n,n)
 return cv.resize(x,n,interpolation=method if method is not None else (cv.INTER_AREA if n[1]<x.shape[0] else cv.INTER_LINEAR))
def load_image(p,n=1024,color=False):
 x=cv.imread(str(p),cv.IMREAD_COLOR if color else cv.IMREAD_GRAYSCALE)
 if x is None:raise IOError(p)
 return x if x.shape[:2]==(n,n) else resize(x,n)

def blur(x,s):return cv.GaussianBlur(x,(0,0),s) if s>0 else x
def avg(x,w):return cv.blur(x,(w,w))

def move(x,m):
 return cv.warpAffine(x,m,x.shape[:2][::-1],flags=cv.WARP_INVERSE_MAP|cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101)
def inv(m):return cv.invertAffineTransform(m)
def mat_at(m,f):
 m=m.copy()
 m[:,2]=f*m[:,2]+(.5*f-.5)*(1-m[:,:2].sum(1))
 return m
def nomat():return np.eye(2,3,dtype='f')

def pick(t):return max(1,min(t-2,2*(t//4))) # use an even-index reference

@lru_cache(maxsize=32)
def grid(n,stride):
 v=(np.arange(0,n,stride,dtype='f')-(n-1)*.5)/(.5*n)
 x,y=np.meshgrid(v,v)
 return x,y,np.minimum(1,np.maximum(0,(.945-np.maximum(abs(x),abs(y)))*12))
def from_params(p,n):
 u,v,s,r=p[:4]
 a=s/(n*.5)
 b=r/(n*.5)
 z=(n-1)*.5
 return np.array([[1+a,-b,u-(a-b)*z],[b,1+a,v-(a+b)*z]],'f')
def params(m,n):
 s=m[0,0]-1
 r=m[1,0]
 z=(n-1)*.5
 return np.array([m[0,2]+(s-r)*z,m[1,2]+(r+s)*z,s*n*.5,r*n*.5],'f')
def compose(A,B):
 return A@np.vstack([B,np.array([0,0,1],dtype='f')])
def pair(t,y,m=None,mode='robust',fast=False):
 # Gradient iterations jointly fit rotation, shift, scale and brightness change.
 n=t.shape[0]
 if m is None:m=nomat()
 p=params(m,n)
 levels=[(2.15,3,3)] if fast else [(4.5,4,7),(2.1,3,6),(1.2,2,4)]
 for sig,stride,count in levels:
  A=blur(t.astype('f'),sig)
  B=blur(y.astype('f'),sig)
  x,z,mask=grid(n,stride)
  a=A[::stride,::stride]
  for _ in range(count):
   C=cv.warpAffine(B,from_params(p,n),(n,n),flags=cv.WARP_INVERSE_MAP|cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
   d=(C-A)[::stride,::stride]
   F=A+C
   gx=cv.Sobel(F,5,1,0,scale=.0625)[::stride,::stride]
   gy=cv.Sobel(F,5,0,1,scale=.0625)[::stride,::stride]
   # The gradient denominator downweights outlying high-contrast boundaries.
   weight=mask/(1.+(d/3.)**2+.11*(gx*gx+gy*gy))
   D=[gx,gy,x*gx+z*gy,x*gy-z*gx,(a-110)*.01,np.ones_like(d)]
   if mode=='lap':
    L=cv.Laplacian(F,5,ksize=1,scale=.5)[::stride,::stride]
    D.extend([L,L*x,L*z])
   J=np.stack(D).reshape(len(D),-1)
   W=J*weight.ravel()
   H=(W@J.T).astype('d')
   diag=np.array([1,1,2,6,.08,.08]+([.2,.2,.2] if mode=='lap' else []))
   H.flat[::len(D)+1]+=diag*(.1+.0001*H[0:2,0:2].trace())
   step=np.linalg.solve(H,W@d.ravel())[:4]
   if not np.all(np.isfinite(step)):break
   p-=np.clip(step,-5,5)
   if sum(step*step)<.0003:break
   if np.linalg.norm(p[:2])>.15*n or np.linalg.norm(p[2:])>.1*n:return m
 return from_params(p,n)

def focus_measures(g):
 # input at 1024, output centers of 4x4 blocks
 n=len(g)//4
 x=g.astype('f')
 low=blur(x,.70)
 hp=low-blur(x,2.1)
 mp=low-blur(x,4.8)
 dog=resize(hp*hp,n)
 coarse=resize(mp*mp,n)
 hf=resize((x-low)**2,n)
 gx=cv.Sobel(low,5,1,0,scale=.125)
 gy=cv.Sobel(low,5,0,1,scale=.125)
 lap=cv.Laplacian(low,5)
 return np.stack([dog,coarse,hf,resize(lap*lap,n),resize(gx*gx+gy*gy,n)])
def peak_stats(raw,ix,sm=.55):
 # The temporal coordinate is a bracket index, not a physical distance.
 a=gaussian_filter1d(raw,sm,axis=0,mode='nearest') if sm else raw
 top=a.argmax(0)
 h,w=np.indices(top.shape)
 hi=a[top,h,w]
 lo=a.min(0)
 j=top.clip(1,len(a)-2)
 z=np.log(a+.18)
 l,c,r=z[j-1,h,w],z[j,h,w],z[j+1,h,w]
 off=np.clip((r-l)*.5/np.maximum(2*c-r-l,.001),-.8,.8)
 interior=(top>0)&(top<len(a)-1)
 t=np.interp(top+interior*off,np.arange(len(ix)),ix).astype('f')
 # Ratio of monotone path length to total variation around the maximum.
 tv=np.abs(np.diff(a,axis=0)).sum(0)
 monot=np.clip((2*hi-a[0]-a[-1])/(tv+1e-6),0,1)
 swing=(hi-lo)/(hi+.2)
 qual=hi/(hi+1.8)*np.clip((swing-.18)/.63,0,1)*monot
 return t,(qual*(.24+.76*interior)).astype('f'),hi,swing,monot

def realign(files):
 # Each estimate starts from its same-parity predecessor. Even frames never use odd data.
 xs=np.stack([load_image(p,256) for p in files])
 n=len(xs)
 j=pick(n)
 M=np.tile(nomat(),(n,1,1))
 for sign in [-1,1]:
  for i in range(j+sign,n if sign==1 else -1,sign):
   old=j if abs(i-j)<2 else i-2*sign
   M[i]=pair(xs[j],xs[i],M[old],mode='lap')
 valid=np.ones((256,256),'f')
 for m in M:
  valid*=cv.warpAffine(np.ones_like(valid),m,valid.shape,flags=cv.WARP_INVERSE_MAP|cv.INTER_NEAREST)
 valid=cv.erode(valid,np.ones((11,11),np.uint8),borderType=cv.BORDER_CONSTANT,borderValue=0)

 return np.stack([mat_at(m,4) for m in M]),valid

def observations(files):
 n=len(files)
 M,valid=realign(files)
 ix=np.arange(0,n,2)
 measures=np.stack([focus_measures(move(load_image(files[i]),M[i])) for i in ix])
 detail,mid,high,lap,ten=measures.transpose(1,0,2,3)
 response=detail+.15*mid+.24*high
 raw=np.stack([blur(x,2.25) for x in response])
 t,c,b,swing,mon=peak_stats(raw,ix)
 c*=valid
 # Compress high-amplitude texture before weighting, to avoid edge halos.
 z=gaussian_filter1d(raw,.4,axis=0,mode='nearest')
 weights=np.power((z+.4)/(z.max(0)+.4),7)
 weights/=weights.sum(0)
 aif=np.zeros((1024,1024,3),'f')
 for i,w in zip(ix,weights):
  im=move(load_image(files[i],color=True),M[i])
  aif+=resize(blur(w,1.0),1024)[:,:,None]*im

 return M,dict(ix=ix,t=t,c=c,valid=valid),cv.cvtColor(np.rint(aif).clip(0,255).astype(np.uint8),cv.COLOR_BGR2GRAY)

levels=np.array([0,.5,.84,1.2,1.6,2.1,2.7,3.4,4.2,5.1,6.1,7.3,8.7,10.4,12.6,15.2,18.3,22,26],'f')
old_levels=np.array([0,.5,1,1.5,2,3,4,5,6,8,10],'f')
@lru_cache(maxsize=128)
def kernel(s):
 r=2*float(s)
 u=np.arange(-int(np.ceil(r)),int(np.ceil(r))+1,dtype='f')
 w=np.clip(r+.5-np.hypot(u[:,None],u),0,1)
 return w/w.sum()
def disk(x,s):
 if s<.12:return x
 return cv.filter2D(x,-1,kernel(s))
def wb(x):
 # Low-pass before pooling; small-scale band carries evidence for mild blur.
 return blur(x,.65)-blur(x,6)
def profile(err,lev):
 # local 3-point non-uniform parabola
 j=err.argmin(0)
 idx=j.clip(1,len(lev)-2)
 h,w=np.indices(idx.shape)
 l,c,r=lev[idx-1],lev[idx],lev[idx+1]
 costs=err[idx,h,w]
 ll=(costs-err[idx-1,h,w])/(c-l)
 rr=(err[idx+1,h,w]-costs)/(r-c)
 offset=-.5*(ll*(r-c)+rr*(c-l))/np.maximum(rr-ll,1e-9)
 est=np.where(j==idx,c+np.clip(offset,(l-c)*.5,(r-c)*.5),lev[j])
 return est.astype('f'),err[j,h,w]
def ref_profiles(x,lev=levels):
 x=x.astype('f')
 n=len(x)
 a=wb(x)
 small=resize(x,n//2)
 half=blur(small,1.7)-blur(small,7.2)
 # For large radii use half-resolution convolution. Do not downsample near focus.
 bank1=[];bank2=[]
 for s in lev:
  if s<4:
   bank1.append(disk(a,s))
  else:
   bank1.append(resize(disk(resize(a,n//2),s*.5),n,cv.INTER_CUBIC))
  bank2.append(disk(half,s*.5))
 return np.stack(bank1),np.stack(bank2)
def pooled(x,stride=4):
 # area within a block and sliding-window average
 return resize(x,len(x)//stride)
def regress(y,banks,lev=levels,legacy=False):
 n=len(y)
 a=wb(y.astype('f'))
 y0=resize(y.astype('f'),n//2)
 b=blur(y0,1.7)-blur(y0,7.2)
 a1,a2=banks
 if legacy:
  cost=np.stack([avg((a-t)**2,35)[2::4,2::4].copy() for t in a1])
  v,e=profile(cost,lev)
  return v,e
 # angular matching via local energy and photometric fit over two bands
 f=pooled(a1[0]**2);h=pooled(a2[0]**2,2)
 e1=avg(f,7);e2=avg(h,13)
 e=avg(f,9)+.32*avg(h,13)
 costs=[]
 for i,s in enumerate(lev):
  u=pooled((a-a1[i])**2)
  v=pooled((b-a2[i])**2,2)
  costs.append(avg(u,7)+.20*avg(v,13))
 costs=np.stack(costs)
 pred,loss=profile(costs,lev)
 # Photometric match and local information; c is an uncalibrated reliability weight.
 quality=(e/(e+2.5))*np.exp(-loss/(.20*e+1.5))
 return pred,quality

def fit_axis(t,c,ix,v,w):
 # Coarse constant speed from reliable textured points at least ~two steps off peak.
 dt=ix[:,None,None]-t[None]
 dist=np.abs(dt)
 sel=(w>.30)&(c>.27)&(dist>=np.maximum(2,len(ix)*.12))&(v<19)
 if sel.sum()<200:
  sel=(w>.12)&(c>.08)&(dist>=2)&(v<23)
 ratio=(v[sel]/np.maximum(dist[sel],.1))
 rate=float(np.clip(np.median(ratio),.025,3.0)) if ratio.size else .35
 spread=float(np.median(np.abs(ratio-rate))/rate) if ratio.size else 1.
 z=t*rate
 lens=ix*rate
 sign=np.sign(dt)
 use=(w*(.08+.92*c)*np.clip((v-.45)/1.25,0,1)*np.clip((24.-v)/4,0,1)).astype('f')
 y=v*sign
 # Frame and surface offsets in sigma units. Robust IRLS with smooth speed.
 for _ in range(5):
  pred=lens[:,None,None]-z
  weight=use/(1+((y-pred)/(.58+.085*v))**2)
  reg=.75*c+.09
  z=(((lens[:,None,None]-y)*weight).sum(0)+reg*t*rate)/(weight.sum(0)+reg)
  offset=(y+z-lens[:,None,None])
  diff=(offset*weight).sum((1,2))/(weight.sum((1,2))+20.)
  adj=gaussian_filter1d(lens+diff-ix*rate,1.,mode='nearest')
  target=ix*rate+adj
  steps=np.diff(ix)*rate
  increments=np.clip(np.diff(target),steps*.52,steps*1.75)
  lens=np.r_[0.,increments.cumsum()].astype('f')
  lens+=np.mean(target-lens)
 lens-=float(lens[0]);z-=float(target[0]) # refine after offset recenter below
 # Local z-coordinate via its peak in the independently calibrated global axis.
 tpos=np.interp(t,ix,lens).astype('f')
 z=tpos.copy()
 # Include endpoint estimates as lower confidence rather than assuming sharpness.
 for _ in range(3):
  err=(lens[:,None,None]-z)-y
  weight=use/(1+(err/(.48+.06*v))**2)
  reg=.3+c*max(1.5,len(ix)*.17)
  z=((weight*(lens[:,None,None]-y)).sum(0)+tpos*reg)/(weight.sum(0)+reg)
 dist_err=np.abs(np.abs(lens[:,None,None]-z)-v)
 resid=((dist_err.clip(0,5)*w).sum(0)/(w.sum(0)+.01))
 valid=c*np.sqrt(w.mean(0))*np.exp(-resid/2.1)
 x=np.interp(np.arange(int(ix[-1])+2),ix,lens).astype('f')
 x[-1]=lens[-1]+(lens[-1]-lens[-2])/(ix[-1]-ix[-2])
 return x,z,valid,rate,spread,int(sel.sum()),resid
def propagate(z,conf,depth=None,mask=None,strength=3.0):
 # Coarse-to-fine weighted graph smoothing. Never create evidence across foreground boundaries.
 def single(z,q,prior,d,m,reg):
  def edge(ax):
   out=1/(1+(np.diff(z,axis=ax)*np.minimum(*((q[1:],q[:-1]) if ax==0 else (q[:,1:],q[:,:-1])))/.58)**2)
   if d is not None:out/=1+(np.diff(d,axis=ax)/.035)**2
   if m is not None:out*=np.where(np.diff(m,axis=ax)!=0,.00003,1.)
   return out.astype('f')
  h=edge(1);v=edge(0)
  data=q/reg
  norm=data.copy()
  norm[:,:-1]+=h;norm[:,1:]+=h;norm[:-1]+=v;norm[1:]+=v
  norm+=1e-7
  rhs=z*data
  it=prior
  for j in range(24):
   a=rhs.copy()
   a[:,:-1]+=h*it[:,1:];a[:,1:]+=h*it[:,:-1]
   a[:-1]+=v*it[1:];a[1:]+=v*it[:-1]
   it=.85*(a/norm)+.15*it
  return it
 n=z.shape[0];out=None
 for scale in (8,4,2,1):
  w=n//scale
  c=resize(conf,w) if scale!=1 else conf
  g=resize(z*conf,w)/(c+1e-9) if scale!=1 else z
  if out is None:
   out=blur(c*g,1.6)/(blur(c,1.6)+1e-8)
  else:out=resize(out,w)
  out=single(g,c,out,resize(depth,w) if depth is not None else None,(resize(mask.astype('f'),w)>.5).astype('uint8') if mask is not None else None,strength/(scale**1.5))
 return out.astype('f')
def run_curve(f,v,w,mask=None,d=None):
 c=f['c'];t=f['t'];ix=f['ix']
 axis,z,q,rate,mad,num,resid=fit_axis(t,c,ix.astype('f'),v[ix],w[ix])
 plain=propagate(z,q)
 guided=propagate(z,q,d,mask)
 si=np.abs(z-guided)
 support=blur(q,4)
 qc=(np.sqrt(np.maximum(q*support,0))*np.exp(-si/2.)*f['valid']).astype('f')
 return dict(axis=axis[:len(v)],rate=rate,spread=mad,anchors=num,z=z,q=q,resid=resid,plain=plain,guided=guided,confidence=qc)

def wplane(z,w,s,reg=.03):
 # Solve weighted planar regression using Gaussian moments in closed form.
 y,x=np.indices(z.shape,dtype='f')
 x=(x-len(x)*.5)/s;y=(y-len(y)*.5)/s
 xx=cv.BORDER_CONSTANT
 def smooth(a):return cv.GaussianBlur(a,(0,0),s,borderType=xx)
 den=smooth(w)
 tot=1/(den+1e-9)
 def center(p):return smooth(w*p)*tot
 X=center(x);Y=center(y);Z=center(z)
 A=np.maximum(center(x*x)-X*X,0)+reg
 B=center(x*y)-X*Y
 C=np.maximum(center(y*y)-Y*Y,0)+reg
 D=center(x*z)-X*Z; E=center(y*z)-Y*Z
 det=np.maximum(A*C-B*B,reg*reg)
 u=(D*C-E*B)/det;v=(E*A-D*B)/det
 o=(x-X)*u+(y-Y)*v
 return Z+np.clip(o,-s*.28,s*.28),den
def planes(z,q,init,mask,depth=None,scales=(12.,5.,2.6)):
 # No truth values are needed; mask and depth are predictions unless labelled as oracle.
 o=init.copy()
 for use in (mask,~mask):
  if not use.any():continue
  w=q*use
  guess=init.copy()
  for s in scales:
   weight=w/(1+((z-guess)/(.60+.13*s))**2)
   hat,den=wplane(z,weight,s)
   a=den/(den+.022)
   if depth is not None:
    # Reduce transfer when the layer is not locally planar across a depth boundary.
    mean_d=blur(weight*depth,s)/(blur(weight,s)+1e-7)
    a*=1/(1+((mean_d-depth)/.086)**2)
   a/=1+((hat-guess)/(1.25+.12*s))**2
   guess+=a*(hat-guess)
  o[use]=guess[use]
 return o
def refined(f,r,mask,depth=None):
 tpos=np.interp(f['t'],np.arange(len(r['axis'])),r['axis']).astype('f')
 z=.40*tpos+.60*r['z']
 q=r['q']
 # Use the measured time response at the peak, even if reblur fit quality is mediocre.
 qual=.75*q+.25*f['c']
 guided=propagate(z,qual,depth,mask)
 p=planes(z,qual,guided,mask,depth)
 return p

def mix_prediction(r,f,surf):
 pos=np.interp(f['t'],np.arange(len(r['axis'])),r['axis']).astype('f')
 Q=np.clip((f['c']-.08)/.45,0,1)
 alpha=Q/(1+((surf-pos)/1.05)**2)
 # Blend separately for strong and weak defocus when inferring the actual map.
 return pos,alpha
def estimate(r,f,surf,idx,mode='select'):
 axis=r['axis'][idx]
 pos,a=mix_prediction(r,f,surf)
 if mode=='select':
  w=a*(.20+.72*np.exp(-(abs(axis-pos)/2.6)**2))
 elif mode=='peak':w=a
 else:w=0.
 return abs(axis-(surf+w*(pos-surf)))

def fuse(v,w,time,weight,mask):
 # Favor reliable direct observations near sharp edges. Suppress changes inconsistent
 # with the focal surface at occlusions; smooth only the residual, not the focus value.
 delta=v-time
 gate=np.clip((w-.08)/.52,0,1)
 gate=gate/(1+(delta/(1.15+.20*time))**2)
 # Weighted residuals restricted to the same side of the subject.
 mean=blur(gate*delta*mask,1.2)/(blur(gate*mask.astype('f'),1.2)+1e-4)
 correction=.55*delta+.45*mean
 a=(.43+.22*np.exp(-np.square(time/2))+.18*np.clip((.2-weight)/.2,0,1))*gate
 return np.clip(time+a*correction,0,26).astype('f')
def candidates(f,r,pr,v,w,i):
 time=estimate(r,f,pr['plane'],i,'peak')
 mixed=fuse(v,w,time,pr['weight'],pr['mask'])
 # Reliability includes direct agreement only when the observation is informative.
 agree=1/(1+np.square((v-time)/(.97+.19*time)))
 conf=np.clip(pr['weight']/.45,0,1)**.6*(1-.6*w*(1-agree))
 return time,mixed,conf


def run(files, out, mask_path=None):
 if len(files)<10:
  raise ValueError("Provide at least 10 ordered images")
 for path in files:
  img=cv.imread(str(path),0)
  if img is None or img.shape!=(1024,1024):
   raise ValueError(f"Expected 1024 x 1024 image: {path}")
 mask=np.ones((256,256),bool)
 if mask_path:
  m=cv.imread(str(mask_path),0)
  if m is None or m.shape!=(1024,1024):
   raise ValueError("Expected 1024 x 1024 subject mask")
  mask=resize(m,256)>127
 M,f,reference=observations(files)
 banks=ref_profiles(reference)
 v,w=map(np.stack,zip(*(regress(move(load_image(p),m),banks) for p,m in zip(files,M))))
 v=v.astype('float16').astype('f')
 w=np.rint(w*255)/255
 r=run_curve(f,v,w)
 plane=refined(f,r,mask)
 pos,_=mix_prediction(r,f,plane)
 weight=np.sqrt(np.maximum(r["confidence"]*blur(r["q"],3),0))*np.exp(-np.clip(abs(pos-plane)-.5,0,30)/2)*f["valid"]
 pr=dict(mask=mask,plane=plane,weight=weight)
 temporal,fusion,conf=map(np.stack,zip(*(candidates(f,r,pr,v[i],w[i],i) for i in range(len(files)))))
 out.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(out/"maps.npz",Temporal=temporal,Fusion=fusion,confidence=conf,
                     valid=f["valid"],mask=mask,axis=r["axis"],M=M,anchor=pick(len(files)))
 for i,value in enumerate(temporal):
  img=np.rint(resize(value*mask,1024).clip(0,255)*256).astype('uint16')
  if not cv.imwrite(str(out/f"{i:04d}_sigma256.png"),img):
   raise IOError(out)

if __name__=="__main__":
 parser=argparse.ArgumentParser()
 parser.add_argument("files",nargs="+",type=Path)
 parser.add_argument("--mask",type=Path)
 parser.add_argument("--out",required=True,type=Path)
 args=parser.parse_args()
 run(args.files,args.out,args.mask)
