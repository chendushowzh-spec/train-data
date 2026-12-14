"""Depth-only / optionally blur-guided segmentation research baselines."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
from skimage.filters import threshold_otsu
from skimage.segmentation import watershed, slic, find_boundaries
from sklearn.mixture import GaussianMixture

def load_map(path):
    p=Path(path)
    if p.suffix.lower()=='.npy':
        a=np.load(p,allow_pickle=False)
    else:
        a=np.asarray(Image.open(p).convert('F'))
    a=np.asarray(a,dtype=np.float32).squeeze()
    if a.ndim!=2 or not np.isfinite(a).all():
        raise ValueError('Expected a finite H x W depth/blur map')
    lo,hi=np.percentile(a,[1,99])
    if hi<=lo:
        lo,hi=float(a.min()),float(a.max())
    return np.clip((a-lo)/max(hi-lo,1e-8),0,1)

def boundary(d):
    g=np.zeros_like(d)
    for s in (1,2,4,8):
        g=np.maximum(g,s*ndi.gaussian_gradient_magnitude(d,s))
    return g

def seeds(d,blur=None):
    # Explicit heuristic: nearer, relatively focused pixels are likely foreground.
    near=d>=np.quantile(d,.85)
    fg=near if blur is None else near & (blur<=np.quantile(blur,.35))
    if not fg.any(): fg=near
    bg=d<=np.quantile(d,.10)
    bg &= ~fg
    if not bg.any(): raise ValueError('Cannot infer distinct seeds from this map')
    return fg,bg

def regions(d,g,n=700):
    # Oversegment in spatial/depth space before graph propagation.
    return slic(d,n_segments=n,compactness=.05,start_label=0,channel_axis=None)

def graph(labels,d,g):
    n=int(labels.max())+1
    edges={}
    for a,b,x,y in [(labels[:,:-1],labels[:,1:],g[:,:-1],g[:,1:]),
                    (labels[:-1,:],labels[1:,:],g[:-1,:],g[1:,:])]:
        m=a!=b
        for i,j,v in zip(a[m],b[m],np.maximum(x[m],y[m])):
            k=tuple(sorted((int(i),int(j))))
            edges.setdefault(k,[]).append(float(v))
    count=np.bincount(labels.ravel(),minlength=n)
    mean=np.bincount(labels.ravel(),weights=d.ravel(),minlength=n)/np.maximum(count,1)
    row=[]; col=[]; val=[]
    for (i,j),v in edges.items():
        # Shared boundary strength plus small local depth difference.
        cost=1e-5+float(np.quantile(v,.75))+.15*abs(mean[i]-mean[j])
        row.extend([i,j]); col.extend([j,i]); val.extend([cost,cost])
    return coo_matrix((val,(row,col)),shape=(n,n)).tocsr()

def node_seeds(labels,fg,bg):
    n=int(labels.max())+1
    count=np.bincount(labels.ravel(),minlength=n)
    f=np.bincount(labels[fg],minlength=n)/np.maximum(count,1)
    b=np.bincount(labels[bg],minlength=n)/np.maximum(count,1)
    fs=np.flatnonzero((f>.3)&(f>b))
    bs=np.flatnonzero((b>.3)&(b>f))
    if not len(fs): fs=np.array([f.argmax()])
    if not len(bs): bs=np.array([b.argmax()])
    bs=np.setdiff1d(bs,fs)
    if not len(bs): raise ValueError('Foreground and background seeds conflict')
    return fs,bs

def bottleneck(adj,indices):
    import heapq
    dist=np.full(adj.shape[0],np.inf); heap=[]
    for i in indices:
        dist[i]=0; heapq.heappush(heap,(0.,int(i)))
    while heap:
        cost,i=heapq.heappop(heap)
        if cost!=dist[i]: continue
        for k in range(adj.indptr[i],adj.indptr[i+1]):
            j=adj.indices[k]; c=max(cost,adj.data[k])
            if c<dist[j]:
                dist[j]=c; heapq.heappush(heap,(c,j))
    return dist

def segment(d,method='minimax',blur=None,fg=None,bg=None,n_segments=700):
    if d.ndim!=2 or not np.isfinite(d).all() or np.ptp(d)<1e-8:
        raise ValueError('Depth must be a nonconstant finite H x W array')
    if blur is not None and blur.shape!=d.shape: raise ValueError('Blur shape mismatch')
    if (fg is None)!=(bg is None): raise ValueError('Provide both seed masks or neither')
    if fg is None: fg,bg=seeds(d,blur)
    else:
        fg=np.asarray(fg,bool); bg=np.asarray(bg,bool)
        if fg.shape!=d.shape or bg.shape!=d.shape or not fg.any() or not bg.any() or (fg&bg).any():
            raise ValueError('Seeds must be nonempty, disjoint, and aligned')
    g=boundary(d)
    extras={'boundary':g,'foreground_seeds':fg,'background_seeds':bg}
    if method=='otsu': m=d>threshold_otsu(d)
    elif method=='gmm':
        model=GaussianMixture(n_components=3,random_state=0).fit(d[::4,::4].reshape(-1,1))
        m=model.predict(d.reshape(-1,1)).reshape(d.shape)==model.means_.argmax()
    elif method=='watershed':
        markers=np.zeros(d.shape,np.int32); markers[fg]=1; markers[bg]=2
        m=watershed(g,markers)==1
    else:
        labels=regions(d,g,n_segments); adj=graph(labels,d,g)
        fs,bs=node_seeds(labels,fg,bg)
        if method=='geodesic':
            f=dijkstra(adj,indices=fs,min_only=True); b=dijkstra(adj,indices=bs,min_only=True)
        elif method in ('minimax','rag'):
            f=bottleneck(adj,fs); b=bottleneck(adj,bs)
        else: raise ValueError(method)
        m=(f<b)[labels]
        extras['regions']=labels
        if method=='rag':
            # Nested connected sublevel sets of graph bottleneck cost.
            # This is a single-linkage RAG hierarchy, not learned surface fitting.
            finite=f[np.isfinite(f)&(f>0)]
            levels=np.unique(np.quantile(finite,[.1,.25,.4,.55,.7,.85])) if finite.size else []
            for k,t in enumerate(levels):
                extras[f'candidate_{k:02d}']=(f<=t)[labels]
    return m.astype(bool),extras

def save_png(path,a):
    a=np.asarray(a)
    if a.dtype==bool: a=a.astype(np.uint8)*255
    else:
        a=np.nan_to_num(a); a=(255*(a-a.min())/max(float(np.ptp(a)),1e-8)).astype(np.uint8)
    Image.fromarray(a).save(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--depth',required=True); p.add_argument('--blur')
    p.add_argument('--rgb',help='Optional aligned RGB for overlay only')
    p.add_argument('--foreground'); p.add_argument('--background')
    p.add_argument('--far-bright',action='store_true',help='Invert depth convention')
    p.add_argument('--method',choices=['otsu','gmm','watershed','geodesic','minimax','rag','all'],default='all')
    p.add_argument('--out',default='outputs'); p.add_argument('--segments',type=int,default=700)
    args=p.parse_args(); d=load_map(args.depth)
    if args.far_bright:d=1-d
    blur=load_map(args.blur) if args.blur else None
    fg=np.asarray(Image.open(args.foreground).convert('L'))>0 if args.foreground else None
    bg=np.asarray(Image.open(args.background).convert('L'))>0 if args.background else None
    methods=['otsu','gmm','watershed','geodesic','minimax','rag'] if args.method=='all' else [args.method]
    for method in methods:
        dest=Path(args.out)/method; dest.mkdir(parents=True,exist_ok=True)
        mask,extra=segment(d,method,blur,fg,bg,args.segments)
        save_png(dest/'mask.png',mask)
        for key,value in extra.items(): save_png(dest/(key+'.png'),value)
        if args.rgb:
            rgb=np.array(Image.open(args.rgb).convert('RGB'))
            if rgb.shape[:2]!=d.shape: raise ValueError('RGB shape mismatch')
            rgb[find_boundaries(mask)]=[255,0,0]; Image.fromarray(rgb).save(dest/'overlay.png')
        print(method, 'foreground fraction:',round(float(mask.mean()),4))
if __name__=='__main__': main()
