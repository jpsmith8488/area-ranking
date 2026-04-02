"""
Enhanced area optimization v2 with non-Euclidean support and equivalence classes.
"""
import numpy as np
from scipy.optimize import minimize
from typing import List, Tuple
import networkx as nx
from networkx.algorithms.planarity import check_planarity
import warnings
warnings.filterwarnings('ignore')

def get_planar_faces(G):
    ok, emb = check_planarity(G)
    if not ok: return [], None
    faces, vis = [], set()
    for v in emb:
        for w in emb.neighbors_cw_order(v):
            if (v,w) in vis: continue
            f = list(emb.traverse_face(v, w))
            for k in range(len(f)):
                vis.add((f[k], f[(k+1)%len(f)]))
            if len(f) >= 3: faces.append(f)
    return faces, emb

def signed_area(pos, face):
    a = 0.0
    for i in range(len(face)):
        j = (i+1) % len(face)
        a += pos[face[i],0]*pos[face[j],1] - pos[face[j],0]*pos[face[i],1]
    return a/2.0

def bounded_area_neg(x, faces, nv):
    pos = x.reshape(nv,2)
    areas = sorted([abs(signed_area(pos,f)) for f in faces], reverse=True)
    return -sum(areas[1:]) if len(areas)>1 else 0.0

def identify_bounded(faces, pos):
    if len(faces)<=1: return faces
    areas = [abs(signed_area(pos,f)) for f in faces]
    mx = int(np.argmax(areas))
    return [f for i,f in enumerate(faces) if i!=mx]

# --- init ---
def init_spring(G, nl, seed=42):
    pd = nx.spring_layout(G, seed=seed)
    pos = np.array([pd[n] for n in nl])
    nti = {n:i for i,n in enumerate(nl)}
    al = sum(np.linalg.norm(pos[nti[u]]-pos[nti[v]]) for u,v in G.edges()) / max(G.number_of_edges(),1)
    if al>1e-10: pos/=al
    return pos

def init_spectral(G, nl):
    try:
        pd = nx.spectral_layout(G)
        pos = np.array([pd[n] for n in nl])
        nti = {n:i for i,n in enumerate(nl)}
        al = sum(np.linalg.norm(pos[nti[u]]-pos[nti[v]]) for u,v in G.edges()) / max(G.number_of_edges(),1)
        if al>1e-10: pos/=al
        return pos
    except: return init_spring(G, nl, 99)

def init_regular(G, nl):
    n = len(nl)
    if all(d==2 for _,d in G.degree()) and nx.is_connected(G):
        pos = np.array([[np.cos(2*np.pi*i/n), np.sin(2*np.pi*i/n)] for i in range(n)])
        el = np.linalg.norm(pos[0]-pos[1])
        if el>1e-10: pos/=el
        return pos
    return init_spring(G, nl)

def init_tutte(G, nl):
    try:
        faces, _ = get_planar_faces(G)
        if not faces: return init_spring(G, nl)
        outer = max(faces, key=len)
        nti = {n:i for i,n in enumerate(nl)}
        nv = len(nl)
        pos = np.zeros((nv,2))
        oset = set(outer); no = len(outer)
        for k,v in enumerate(outer):
            a = 2*np.pi*k/no
            pos[nti[v]] = [np.cos(a), np.sin(a)]
        interior = [v for v in nl if v not in oset]
        if not interior:
            al = sum(np.linalg.norm(pos[nti[u]]-pos[nti[v]]) for u,v in G.edges()) / max(G.number_of_edges(),1)
            if al>1e-10: pos/=al
            return pos
        ii = {v:k for k,v in enumerate(interior)}
        ni = len(interior)
        A = np.zeros((ni,ni)); bx = np.zeros(ni); by = np.zeros(ni)
        for v in interior:
            i = ii[v]; nb = list(G.neighbors(v)); A[i,i] = len(nb)
            for w in nb:
                if w in ii: A[i,ii[w]] = -1
                else: bx[i]+=pos[nti[w],0]; by[i]+=pos[nti[w],1]
        ix = np.linalg.solve(A, bx); iy = np.linalg.solve(A, by)
        for v in interior: pos[nti[v]] = [ix[ii[v]], iy[ii[v]]]
        al = sum(np.linalg.norm(pos[nti[u]]-pos[nti[v]]) for u,v in G.edges()) / max(G.number_of_edges(),1)
        if al>1e-10: pos/=al
        return pos
    except: return init_spring(G, nl)

# --- Euclidean optimizer ---
def optimize_area_euclidean(G, n_restarts=50):
    nl = sorted(G.nodes()); nv = len(nl); nti = {n:i for i,n in enumerate(nl)}
    edges = list(G.edges())
    faces, _ = get_planar_faces(G)
    if not faces: return 0.0, np.zeros((nv,2)), nl, [], True
    fi = [[nti[v] for v in f] for f in faces]
    cons = []
    for u,v in edges:
        i,j = nti[u], nti[v]
        def mc(ii,jj):
            def c(x):
                p=x.reshape(nv,2); dx=p[ii,0]-p[jj,0]; dy=p[ii,1]-p[jj,1]
                return dx*dx+dy*dy-1.0
            return c
        cons.append({'type':'eq','fun':mc(i,j)})
    cons.append({'type':'eq','fun':lambda x:x[0]})
    cons.append({'type':'eq','fun':lambda x:x[1]})
    if nv>=2: cons.append({'type':'eq','fun':lambda x:x[3]})
    obj = lambda x: bounded_area_neg(x, fi, nv)
    best_pos=None; best_area=-np.inf; rng=np.random.default_rng(12345)
    inits = [init_regular(G,nl).flatten(), init_spring(G,nl,42).flatten(),
             init_spectral(G,nl).flatten(), init_tutte(G,nl).flatten()]
    for s in [7,13,31,67,101,137,199]: inits.append(init_spring(G,nl,s).flatten())
    while len(inits)<n_restarts: inits.append((rng.standard_normal((nv,2))*0.5).flatten())
    for x0 in inits:
        try:
            r = minimize(obj, x0, method='SLSQP', constraints=cons, options={'maxiter':2000,'ftol':1e-14})
            if r.success or abs(r.fun)>0:
                pos=r.x.reshape(nv,2)
                me=max(abs(np.linalg.norm(pos[nti[u]]-pos[nti[v]])-1.0) for u,v in edges)
                a=-r.fun
                if me<1e-4 and a>best_area: best_area=a; best_pos=pos
        except: continue
    if best_pos is None: best_area, best_pos = _penalty(nv, nti, edges, fi, rng)
    valid=True
    if best_pos is None: best_pos=np.zeros((nv,2)); best_area=0.0; valid=False
    else:
        me=max(abs(np.linalg.norm(best_pos[nti[u]]-best_pos[nti[v]])-1.0) for u,v in edges)
        valid = me<1e-4
    return best_area, best_pos, nl, identify_bounded(fi, best_pos), valid

def _penalty(nv, nti, edges, fi, rng):
    best_a=-np.inf; best_p=None
    for _ in range(60):
        x0=(rng.standard_normal((nv,2))*0.3).flatten(); cx=x0.copy()
        for pw in [1,10,100,1000,10000,100000]:
            def po(x, pw=pw):
                pos=x.reshape(nv,2)
                areas=sorted([abs(signed_area(pos,f)) for f in fi], reverse=True)
                av=sum(areas[1:]) if len(areas)>1 else 0.0
                pen=sum((np.linalg.norm(pos[nti[u]]-pos[nti[v]])**2-1.0)**2 for u,v in edges)
                pen+=x[0]**2+x[1]**2
                if nv>=2: pen+=x[3]**2
                return -av+pw*pen
            try: r=minimize(po, cx, method='L-BFGS-B', options={'maxiter':500}); cx=r.x
            except: break
        pos=cx.reshape(nv,2)
        me=max(abs(np.linalg.norm(pos[nti[u]]-pos[nti[v]])-1.0) for u,v in edges)
        if me<5e-3:
            areas=sorted([abs(signed_area(pos,f)) for f in fi], reverse=True)
            a=sum(areas[1:]) if len(areas)>1 else 0.0
            if a>best_a: best_a=a; best_p=pos
    return best_a, best_p

# --- Spherical ---
def sph_dist(p1,p2,R=1.0): return R*np.arccos(np.clip(np.dot(p1,p2),-1,1))

def sph_tri_area(p1,p2,p3,R=1.0):
    a=np.arccos(np.clip(np.dot(p2,p3),-1,1))
    b=np.arccos(np.clip(np.dot(p1,p3),-1,1))
    c=np.arccos(np.clip(np.dot(p1,p2),-1,1))
    s=(a+b+c)/2.0
    if any(v<=1e-15 for v in [s,s-a,s-b,s-c]): return 0.0
    try: return 4*np.arctan(np.sqrt(np.tan(s/2)*np.tan((s-a)/2)*np.tan((s-b)/2)*np.tan((s-c)/2)))*R*R
    except: return 0.0

def sph_poly_area(pts,face,R=1.0):
    if len(face)<3: return 0.0
    return sum(sph_tri_area(pts[face[0]],pts[face[i]],pts[face[i+1]],R) for i in range(1,len(face)-1))

def optimize_area_spherical(G, edge_length=0.5, R=1.0, n_restarts=50):
    nl=sorted(G.nodes()); nv=len(nl); nti={n:i for i,n in enumerate(nl)}
    edges=list(G.edges())
    faces,_=get_planar_faces(G)
    if not faces: return 0.0, np.zeros((nv,3)), nl, [], True
    fi=[[nti[v] for v in f] for f in faces]
    def to3d(p):
        pts=np.zeros((nv,3))
        for i in range(nv):
            th,ph=p[2*i],p[2*i+1]
            pts[i]=[np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)]
        return pts
    def obj(p):
        pts=to3d(p)
        areas=sorted([sph_poly_area(pts,f,R) for f in fi], reverse=True)
        return -sum(areas[1:]) if len(areas)>1 else 0.0
    cons=[]
    for u,v in edges:
        i,j=nti[u],nti[v]
        def mc(ii,jj):
            def c(p): pts=to3d(p); return sph_dist(pts[ii],pts[jj],R)-edge_length
            return c
        cons.append({'type':'eq','fun':mc(i,j)})
    best_a=-np.inf; best_p=None; rng=np.random.default_rng(54321)
    for _ in range(n_restarts):
        p0=np.zeros(2*nv)
        for i in range(nv): p0[2*i]=rng.uniform(0.3,2.8); p0[2*i+1]=rng.uniform(0,2*np.pi)
        try:
            r=minimize(obj, p0, method='SLSQP', constraints=cons, options={'maxiter':2000,'ftol':1e-12})
            pts=to3d(r.x)
            me=max(abs(sph_dist(pts[nti[u]],pts[nti[v]],R)-edge_length) for u,v in edges)
            if me<1e-3:
                a=-r.fun
                if a>best_a: best_a=a; best_p=pts
        except: continue
    valid=best_p is not None
    if not valid: best_p=np.zeros((nv,3)); best_a=0.0
    bounded=[]
    if valid:
        areas=[sph_poly_area(best_p,f,R) for f in fi]
        if len(areas)>1:
            mx=int(np.argmax(areas))
            bounded=[f for i,f in enumerate(fi) if i!=mx]
    return best_a, best_p, nl, bounded, valid

# --- Hyperbolic ---
def hyp_dist(p1,p2):
    d2=np.sum((np.asarray(p1)-np.asarray(p2))**2)
    n1,n2=np.sum(np.asarray(p1)**2),np.sum(np.asarray(p2)**2)
    den=(1-n1)*(1-n2)
    if den<=0: return 1e10
    return np.arccosh(max(1+2*d2/den,1.0))

def hyp_angle(a,b,c):
    az,bz,cz=complex(*a),complex(*b),complex(*c)
    bt=(bz-az)/(1-np.conj(az)*bz)
    ct=(cz-az)/(1-np.conj(az)*cz)
    return abs(np.angle(ct/bt)) if abs(bt)>1e-15 else 0.0

def hyp_tri_area(p1,p2,p3):
    return max(np.pi-(hyp_angle(p1,p2,p3)+hyp_angle(p2,p1,p3)+hyp_angle(p3,p1,p2)),0.0)

def hyp_poly_area(pos,face):
    if len(face)<3: return 0.0
    return sum(hyp_tri_area(pos[face[0]],pos[face[i]],pos[face[i+1]]) for i in range(1,len(face)-1))

def optimize_area_hyperbolic(G, edge_length=1.0, n_restarts=50):
    nl=sorted(G.nodes()); nv=len(nl); nti={n:i for i,n in enumerate(nl)}
    edges=list(G.edges())
    faces,_=get_planar_faces(G)
    if not faces: return 0.0, np.zeros((nv,2)), nl, [], True
    fi=[[nti[v] for v in f] for f in faces]
    def obj(x):
        pos=x.reshape(nv,2)
        for i in range(nv):
            if np.linalg.norm(pos[i])>=0.999: return 1e10
        areas=sorted([hyp_poly_area(pos,f) for f in fi], reverse=True)
        return -sum(areas[1:]) if len(areas)>1 else 0.0
    cons=[]
    for u,v in edges:
        i,j=nti[u],nti[v]
        def mc(ii,jj):
            def c(x): pos=x.reshape(nv,2); return hyp_dist(pos[ii],pos[jj])-edge_length
            return c
        cons.append({'type':'eq','fun':mc(i,j)})
    bounds=[(-0.95,0.95)]*(2*nv)
    best_a=-np.inf; best_p=None; rng=np.random.default_rng(67890)
    for _ in range(n_restarts):
        x0=rng.uniform(-0.3,0.3,2*nv)
        try:
            r=minimize(obj, x0, method='SLSQP', constraints=cons, bounds=bounds, options={'maxiter':2000,'ftol':1e-12})
            pos=r.x.reshape(nv,2)
            ok=all(np.linalg.norm(pos[i])<0.999 for i in range(nv))
            if ok:
                me=max(abs(hyp_dist(pos[nti[u]],pos[nti[v]])-edge_length) for u,v in edges)
                if me<1e-2:
                    a=-r.fun
                    if a>best_a: best_a=a; best_p=pos
        except: continue
    valid=best_p is not None
    if not valid: best_p=np.zeros((nv,2)); best_a=0.0
    return best_a, best_p, nl, identify_bounded(fi, best_p) if valid else [], valid

# --- Equivalence ---
def topo_sig(G):
    core=nx.k_core(G,k=2)
    if core.number_of_nodes()==0: return "no_core"
    wl=nx.weisfeiler_lehman_graph_hash(core)
    deg=tuple(sorted(d for _,d in core.degree()))
    cn=set(core.nodes())
    pend=sorted(sum(1 for w in G.neighbors(v) if w not in cn) for v in sorted(cn))
    pend=[p for p in pend if p>0]
    return f"{wl}_{deg}_p{tuple(pend)}"

def collapse_equivalences(configs):
    from collections import defaultdict
    groups=defaultdict(list)
    for c in configs: groups[topo_sig(c['graph'])].append(c)
    out=[]
    for sig,grp in groups.items():
        grp.sort(key=lambda c:c['area'], reverse=True)
        b=grp[0].copy(); b['equiv_count']=len(grp); out.append(b)
    return out

def verify_edge_lengths(pos, G, nl, tol=1e-4):
    nti={n:i for i,n in enumerate(nl)}
    me=max(abs(np.linalg.norm(pos[nti[u]]-pos[nti[v]])-1.0) for u,v in G.edges())
    return me<tol, me
