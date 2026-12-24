"""Loop first, then spend each extra kilometre on unserved neighbourhoods."""
import json, sys
import numpy as np
import networkx as nx
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path

def design(city):
    p = np.array(city["peaks"])
    cells = np.array(city["people"])
    xy, w = cells[:,:2], cells[:,2]
    w = w / w.sum()
    n = len(p)
    d = cdist(p,p)
    tree = minimum_spanning_tree(d).toarray()
    net = tree + tree.T
    i,j = np.triu_indices(n,1)
    dist = d[i,j]
    # Score shortcuts by detour saved plus vulnerable kilometres protected.
    while True:
        g = nx.from_numpy_array(net)
        routes = shortest_path(net)
        gain = np.zeros(len(i))
        for a,b in list(nx.bridges(g)):
            g.remove_edge(a,b)
            side = np.zeros(n,bool)
            side[list(nx.node_connected_component(g,a))] = True
            gain += net[a,b]*(side[i]^side[j])
            g.add_edge(a,b)
        if gain.max()==0 and (routes[i,j]/dist).mean()<1.29:
            break
        candidates = np.where((net[i,j]==0)&((dist<9)|(gain>0)))[0]
        if not len(candidates):
            break
        inv = 1/(d+np.eye(n))
        def benefit(k):
            path = routes[:,i[k],None]+dist[k]+routes[j[k],:]
            saving = (np.maximum(0,routes-path)*inv).sum()
            return (saving/n + 0.65*gain[k])/dist[k]
        k = max(candidates,key=benefit)
        a,b = i[k],j[k]
        net[a,b] = net[b,a] = d[a,b]
    nodes = p.tolist()
    links = np.argwhere(np.triu(net)>0).tolist()
    population = cells[:,2].sum()
    target = np.clip(.695+.075*np.log(population/3000000),.655,.75)
    # Bend through nearby clusters before adding new track. Limit detour
    # on each original segment so shortcuts remain useful.
    index = cKDTree(xy)
    def served(u,v):
        length = np.linalg.norm(v-u)
        ids = np.asarray(index.query_ball_point((u+v)/2,1+length/2),int)
        delta = xy[ids]-u
        t = np.clip(delta@(v-u)/length**2,0,1)
        return ids[np.linalg.norm(delta-t[:,None]*(v-u),axis=1)<.998]
    segments = []
    for a,b in links:
        m = max(1,round(d[a,b]/3))
        last = a
        for h in range(1,m+1):
            dest = b
            if h<m:
                dest = len(nodes)
                nodes.append((p[a]+(p[b]-p[a])*h/m).tolist())
            segments.append((last,dest))
            last = dest
    count = np.zeros(len(w),int)
    for a,b in segments: count[served(np.array(nodes[a]),np.array(nodes[b]))]+=1
    links = []
    for a,b in segments:
        u,v = np.array(nodes[a]),np.array(nodes[b])
        length = np.linalg.norm(v-u)
        normal = (v-u)[::-1]*[-1,1]/length
        old = served(u,v)
        count[old]-=1
        free = w*(count==0)
        best = free[old].sum()
        win = None
        for h in (.3,.5,.7):
            for z in (-.19,-.13,-.07,.07,.13,.19):
                mid = u+h*(v-u)+normal*z*length
                if abs(mid).max()>30: continue
                ids = np.union1d(served(u,mid),served(mid,v))
                value = free[ids].sum()-.001*(np.linalg.norm(u-mid)+np.linalg.norm(v-mid)-length)
                if value>best:
                    best,win = value,(mid,ids)
        if win is not None:
            mid,old = win
            links.extend([[a,len(nodes)],[len(nodes),b]])
            nodes.append(mid.tolist())
        else:
            links.append([a,b])
        count[old]+=1
    covered = count>0
    # Extend from intersections along short straight corridors.
    index = cKDTree(xy)
    directions = np.arange(20)*np.pi/10
    rays = np.column_stack([np.cos(directions),np.sin(directions)])
    options = []
    def grow(a):
        start = np.array(nodes[a])
        for ray in rays:
            for length in (1.3,2.6,4.5):
                end = start + ray*length
                if abs(end).max()>30: continue
                ids = np.array(index.query_ball_point((start+end)/2,1+length/2),int)
                delta = xy[ids]-start
                nearest = np.clip(delta@ray,0,length)
                ids = ids[np.linalg.norm(delta-nearest[:,None]*ray,axis=1)<.997]
                if len(ids):
                    options.append((a,end,length,ids))
    for a in range(len(nodes)): grow(a)
    for _ in range(120):
        if w[covered].sum()>=target: break
        left = w*(~covered)
        a,end,length,ids = max(options,key=lambda o:left[o[3]].sum()/o[2])
        # Once most residents have access, avoid chasing sparse outliers.
        marginal = left[ids].sum()/length
        if not marginal or (w[covered].sum()>.61 and marginal < .00078):
            break
        covered[ids] = True
        links.append([a,len(nodes)])
        nodes.append(end.tolist())
        grow(len(nodes)-1)
    # Pull free bends taut. Keep the entire coverage budget and cap
    # the combined length through each junction.
    coords = np.array(nodes)
    adj = [[] for _ in nodes]
    count[:] = 0
    for a,b in links:
        adj[a].append(b)
        adj[b].append(a)
        count[served(coords[a],coords[b])] += 1
    target = min(target, w[count>0].sum())
    for step in (1.0,.45,.2,.08):
        for k in range(len(nodes)-1,n-1,-1):
            v = coords[k].copy()
            neighbours = coords[adj[k]]
            for u in neighbours:
                count[served(v,u)] -= 1
            required = target - w[count>0].sum()
            free = w*(count==0)
            best = np.linalg.norm(neighbours-v,axis=1).sum()
            for cand in v + rays[::2]*step:
                cost = np.linalg.norm(neighbours-cand,axis=1).sum()
                if cost >= best or np.min(np.linalg.norm(neighbours-cand,axis=1))<.03 or abs(cand).max()>30: continue
                ids = np.unique(np.concatenate([served(cand,u) for u in neighbours]))
                if free[ids].sum() >= required:
                    best = cost
                    coords[k] = cand
            for u in neighbours:
                count[served(coords[k],u)] += 1
    nodes = coords.tolist()
    return dict(nodes=nodes,links=links,peaks=list(range(n)))

if __name__ == '__main__':
    with open(sys.argv[1]) as f: network = design(json.load(f))
    with open(sys.argv[2],'w') as f: json.dump(network,f)
