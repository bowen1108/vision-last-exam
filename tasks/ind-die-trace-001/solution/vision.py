"""Video observations. All dimensions come from the candidate's camera file."""
import subprocess
import numpy as np
from scipy import ndimage as ndi

FFMPEG = "ffmpeg"


def frames(path, w, h):
    """Decode luma and the difference between the two chroma channels."""
    args = [FFMPEG, "-v", "error", "-threads", "2", "-i", str(path)]
    n = w*h
    with subprocess.Popen(args + ["-pix_fmt", "yuv420p", "-f", "rawvideo", "-"], stdout=subprocess.PIPE) as pipe:
        while raw := pipe.stdout.read(n*3//2):
            pixels = np.frombuffer(raw, np.uint8)
            y = pixels[:n].reshape(h, w)
            uv = pixels[n:].reshape(2, h//2, w//2)
            yield y, np.subtract(uv[0], uv[1], dtype=np.int16)
        if pipe.wait():
            raise RuntimeError("decode failed")


def spans(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


class Camera:
    def __init__(self, m):
        self.m = m
        self.w, self.h, self.fps = map(m["frame"].get, ("width", "height", "fps"))
        self.wells = np.asarray(m["positions"])
        self.hd = m["head"]
        c = m["camera"]
        self.eye = np.array(c["position"])
        z = c["looks_at"] - self.eye
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1])
        x /= np.linalg.norm(x)
        self.mat = np.array([x*c["focal_px"], np.cross(z, x)*c["focal_px"], z]).T

    def project(self, x, y, z):
        p = (np.stack(np.broadcast_arrays(x, y, z), -1)-self.eye) @ self.mat
        return p[..., :2]/p[..., 2:] + [self.w/2, self.h/2]


class Film(Camera):
    def __init__(self, m, path):
        super().__init__(m)
        # Keep quarter-resolution luma, the arm ends and a narrow chroma strip.
        self.path = path
        left, right, small, stripes, chroma = [], [], [], [], []
        for image, color in frames(path, self.w, self.h):
            small.append(image[2::4, 2::4].copy())
            chroma.append(color[1::2, 1::2].astype(np.int8))
            for arm, patch in [(left, image[:, :32]), (right, image[:, -32:])]:
                profile = patch.mean(axis=1)
                arm.append(profile)
                # The light steel rail is the brightest horizontal stripe.
                center = ndi.uniform_filter1d(profile, 36).argmax()
                stripes.append(color[max(0,center//2-4):center//2+5].mean(0))
        self.small = np.array(small)
        self.chroma = np.array(chroma)
        del small, chroma
        self.n = len(self.small)
        self.time = (np.arange(self.n)+0.5)/self.fps
        arm = np.array([left,right])
        bands = np.array(stripes).reshape(self.n, 2, -1).transpose(1,0,2)
        self.positions = np.array([self.track(k, arm[k], bands[k]) for k in range(2)])
        # Calibrate on the dark holes and the blue front face of the housing.
        self.dark = np.percentile(self.small[0], 2)
        self.neutral, self.blue = np.percentile(bands, [20,95])
        self.face = np.median(self.small[::8][self.chroma[::8] > self.blue*.85])

    def track(self, k, arm, bands):
        # Invert the projected lower edge of the bright top face of the rail.
        hd = self.hd
        steel = np.percentile(arm, 97)
        base = np.median(arm)
        high = arm > (base + .71*(steel-base))
        line = self.h - np.argmax(high[:, ::-1], 1)
        good = (high.sum(1) >= 20)
        yy = np.linspace(-10, self.wells[:,1].max()+10, 512)
        edge = self.project(0, yy-hd["arm_y"]/2, hd["arm_z_high"])[:,1]
        y = np.interp(line, edge[::-1], yy[::-1])
        # A blue housing interrupts the rail. Find the first sustained change
        # in chroma, then undo perspective on its nearest silhouette edge.
        if k:
            bands = bands[:, ::-1]
        lo, hi = np.percentile(bands, [20,95])
        blue = ndi.uniform_filter1d(bands, 5, axis=1) > (lo+hi)/2
        xedge = blue.argmax(1)*2.
        if k:
            xedge = self.w-xedge
        top = hd["z_high"]
        side = -hd["box_y"]/2
        near = self.project(self.eye[0]+1, y+side, top)
        far = self.project(self.eye[0]+1, y-side, top)
        back = self.project(self.eye[0]+1, y-side, hd["z_low"])
        height = self.project(self.eye[0]+1, y+side, hd["z_low"])
        v = np.minimum(near[:,1]+2, line-16)
        def scale(other):
            return ((near[:,0]-self.w/2) + (v-near[:,1])*(other[:,0]-near[:,0])/(other[:,1]-near[:,1]))
        dx = xedge-self.w/2
        x = self.eye[0] + np.where((dx<0) != bool(k), dx/scale(height), dx/((far[:,0]-self.w/2) + (v-far[:,1])*(back[:,0]-far[:,0])/(back[:,1]-far[:,1]))) + (1-2*k)*hd["box_x"]/2
        pos = np.stack((x, y), 1)
        pos[~good | ~blue.any(1)] = hd["home"]["LR"[k]]
        return pos

    def stops(self,k):
        pos = self.positions[k]
        dist = np.linalg.norm(pos[:, None, :] - self.wells, axis=-1)
        stops = []
        for i, d in enumerate(dist.T):
            for a,b in spans(ndi.binary_closing(d < 4.5, structure=np.ones(3))):
                if b-a >= .38*self.fps:
                    stops.append((a,b,i))
        return sorted(stops)

    def profiles(self):
        # Sample strips across and on either side of the predicted front edge.
        x,y = self.positions.transpose(2,0,1)
        die = self.m["die"]
        p = self.project(x, y-die["side"]/2, self.m["nozzle"]["z_raised"])
        width = self.project(x+die["side"],y-die["side"]/2,self.m["nozzle"]["z_raised"])[...,0]-p[...,0]
        ix = np.floor(p[...,0,None]+width[...,None]*np.linspace(-1.,1.,51)).astype(int)
        iy = np.floor(p[...,1,None]+np.arange(-11,13)).astype(int)
        np.clip(ix,0,self.w-1,out=ix)
        np.clip(iy,0,self.h-1,out=iy)
        patch = np.empty((2,self.n,24,51),np.uint8)
        self.col = np.empty_like(patch, dtype=np.int16)
        for j,(image,chroma) in enumerate(frames(self.path,self.w,self.h)):
            self.col[:,j] = chroma[iy[:,j,:,None]//2,ix[:,j,None,:]//2]
            patch[:,j] = image[iy[:,j,:,None],ix[:,j,None,:]]
        return patch

    def load_scores(self, patch, col):
        # Unit contrast runs from a well to the face of a housing. Reward
        # the flat top and dark front band, penalize a hole, occlusion by
        # another blue head, and a band extending into the background.
        p = (patch.astype(float)-self.dark)/(self.face-self.dark)
        col = (col.astype(float)-self.neutral)/(self.blue-self.neutral)
        c = p[:,:,16:35].mean(2)
        s = p[:,:,[*range(8),*range(43,51)]].mean(2)
        x = col[:,6:12,16:35].mean((1,2))
        y = col[:,6:12,:][:,:,[*range(7),*range(44,51)]].mean((1,2))
        top = c[:,3:6].mean(1)
        band = c[:,9:13].min(1)
        below = c[:,17:22].mean(1)
        around = s[:,9:13].mean(1)
        r = np.minimum(top,1.04)-band
        contrast = np.minimum.reduce([r, below-band+.1, around-band+.1])
        upper = col[:,3:8,16:35].mean(1).mean(1)
        score = (np.clip(r,0,.66) - abs(top-1) - 2.2*np.maximum(0,.24-band)
                 + np.clip((x-y/2)*1.45,0,.30) - 2*np.maximum(0,x-.42)
                 + .5*np.clip(contrast,0,.38) + 3*np.clip(upper-.21,-.22,0)
                 + .5*np.clip(below-band-.1,-.28,.28))
        # A second edge one thickness lower, with recovery just below it.
        low = c[:,13:15].mean(1)
        two = np.minimum.reduce([top-.18,around,below,c[:,15:17].mean(1)])-low
        # A shadow or a partly hidden edge should not vote on thickness.
        # Use the clearest quarter second for the second band.
        best = np.argsort(score, kind="stable")[-max(2,round(self.fps*.24)):]
        one = np.sort(score)[-max(2,round(self.fps*.12)):].mean()
        return float(one), float(np.median(two[best]))

    def dips(self):
        patches = self.profiles()
        events = []
        for k,h in enumerate("LR"):
            stops = self.stops(k)
            for j,(a,b,i) in enumerate(stops):
                p = stops[j+1][0] if j+1<len(stops) else self.n
                u,v = max(0,min(b-2,(a+b)//2+round(.30*self.fps))), min(self.n,p+2)
                inds = np.arange(u,v)
                inds = inds[(self.positions[k,inds,0]>-5) & (self.positions[k,inds,0]<self.wells[:,0].max()+20)]
                one,two = self.load_scores(patches[k,inds], self.col[k,inds]) if len(inds) else (0.,0.)
                loaded = one > .5
                out = 1+int(two>.07) if loaded else 0
                t = min((a+b)/2,a+.39*self.fps)/self.fps
                events.append(dict(kind="dip", t=float(t), head=h, well=i, out=out,
                                   score=[round(one,3),round(two,3)]))
        return events

    def pens(self):
        # Look for a shaft entering through the near edge, then a bright
        # narrow tip reaching into a hole, first at pickup, then at release.
        black = self.small[:,-4:-1] < self.dark+.63*(self.face-self.dark)
        active = (black.sum((1,2))>5)
        xy = np.floor(self.project(*self.wells.T,0)/4).astype(int)
        x = xy[:,0,None,None]+np.arange(-2,3)
        y = xy[:,1,None,None]+np.arange(4)[:,None]
        for a,b in spans(ndi.binary_closing(active,structure=np.ones(6))):
            if (b-a)<self.fps*.6:
                continue
            win = self.small[a:b,y,x].astype(float)
            # A narrow bright tip must share the opening with dark pixels.
            # A bright rail covers the entire patch and fails this test.
            dark = (win < self.dark+.4*(self.face-self.dark)).mean((2,3))
            tip = np.maximum(win-self.face,0).sum((2,3)) * dark
            # Discard simultaneous rods near a machine head.
            for track in self.positions:
                uv = self.project(*track[a:b].T,0)/4
                delta = uv[:,None,:] - xy
                near = (abs(delta[...,0])<16) & (delta[...,1]>=-6) & (delta[...,1]<75)
                tip[near] = 0
            c = (b-a)//2
            # During a dip the tip stays in the same well for several frames.
            src,dst = [int(np.sort(part,axis=0)[-4:].sum(0).argmax()) for part in (tip[:c],tip[c:])]
            if src!=dst:
                yield dict(kind="pen",t=(a+b)/2/self.fps,src=src,dst=dst)

    def turns(self):
        # Score orientations modulo 90 degrees in the plane of the table.
        # The interpolated bank can be built directly from the opening sizes.
        y,x = np.mgrid[-31:32:2,-31:32:2].astype(float)
        circle = x*x+y*y < 32**2
        grid = np.stack([x[circle],y[circle]],-1)
        angles = np.arange(-44,46,2)
        for i in (0,2,4,12,14,16):
            ids = [i,i+1,i+6,i+7]
            center = self.wells[ids].mean(0)
            rad = (self.wells[ids[-1]]-center)
            bank = []
            for theta in np.deg2rad(angles):
                c,s = np.cos(theta),np.sin(theta)
                uv = abs(grid @ [[c,-s],[s,c]])
                d = abs(uv-rad).max(1)
                bank.append((d<self.m["well_opening"]/2)*.65 + (d<self.m["magazine"]/2)*.35)
            bank = np.array(bank, np.float32)
            bank = (bank-bank.mean(1,keepdims=True))/bank.std(1,keepdims=True)
            x,y = (self.project(*(center+grid).T,0)/4).astype(int).T
            data = self.small[:,y,x].astype(np.float32)
            data = (data.mean(1,keepdims=True)-data)/data.std(1,keepdims=True).clip(1)
            corr = data @ bank.T/len(grid)
            best = angles[corr.argmax(1)]
            ok = (corr.max(1)>.7)
            # Require a continuous excursion bracketed by aligned magazines.
            for a,b in spans(ndi.binary_closing(ok & (abs(best)>=6),structure=np.ones(2))):
                if a<1 or b>=self.n or b-a<2 or not ok[a-1:b+1].all():
                    continue
                advance = (np.diff(best[a-1:b+1])+45)%90-45
                q = round(advance.sum()/90)
                if q:
                    yield dict(kind="turn", t=(a+b)/2/self.fps, ids=ids, q=q)

    def free_pixels(self):
        # Find compact moderately blue squares with no adjacent housing.
        x,y = self.positions.transpose(2,0,1)
        ref = self.project(x,y,self.m["nozzle"]["z_raised"])
        holes = self.project(x,y,0)
        hd = self.hd
        # Use the actual projected housing rather than a fixed-width mask.
        # Nearby airborne objects can pass the side of a receding head.
        corners = np.array([self.project(x+dx,y+dy,z)
                            for dx in (-hd["box_x"]/2,hd["box_x"]/2)
                            for dy in (-hd["box_y"]/2,hd["box_y"]/2)
                            for z in (hd["z_low"],hd["z_high"])])
        lo,hi = corners.min(0)-4, corners.max(0)+4
        for j in range(self.n):
            im,col = self.small[j], self.chroma[j]
            mask = ((col>self.neutral+.19*(self.blue-self.neutral)) &
                    (col<self.neutral+.6*(self.blue-self.neutral)) &
                    (im>self.face-.25*(self.face-self.dark)) &
                    (im<self.face+.24*(self.face-self.dark)))
            for (u,v),(t,b),(xl,yt),(xr,yb) in zip(ref[:,j],holes[:,j],lo[:,j],hi[:,j]):
                mask[max(int(yt)//4,0):int(yb)//4,max(0,int(xl)//4):max(0,int(xr)//4)] = False
                mask[max(int(v)//4,0):int(b+32)//4,max(0,int(min(u,t)-36)//4):max(0,int(max(u,t)+36)//4)] = False
            if mask.sum() < 14:
                continue
            labs,num = ndi.label(mask, np.ones((3,3)))
            counts = np.bincount(labs.ravel())[1:]
            if num and counts.max()>=14:
                py,px = np.where(labs==counts.argmax()+1)
                a,b = round(py.mean()), round(px.mean())
                if (col[max(0,a-5):a+6,max(0,b-5):b+6] > self.blue*.72).sum()<5:
                    yield j,int(counts.max()),px.mean()*4+2,py.mean()*4+2

    def flights(self, pens):
        track = np.array([p for p in self.free_pixels()
                          if all(abs(self.time[p[0]]-e["t"])>1.1 for e in pens)])
        if not len(track):
            return
        # Fit a ballistic arc between two well centers. Vary endpoint times
        # and peak height since the first and last exposures can be partial.
        d = np.linalg.norm(self.wells[:,None]-self.wells,axis=2)
        src,dst = np.where((d>0) & (d<2*d[d>0].min()))
        for seg in np.split(track,np.flatnonzero(np.diff(track[:,0])>2)+1):
            if len(seg)<3:
                continue
            frames = seg[:,0]
            lag = np.arange(.0, .14*self.fps, .5)
            z = np.linspace(0,self.m["nozzle"]["z_raised"],21)
            left,right,height = np.meshgrid(lag,lag,z)
            a = frames[0]-left.reshape(-1,1)
            b = frames[-1]+right.reshape(-1,1)
            u = (frames-a)/(b-a)
            lift = 4*height.reshape(-1,1)*u*(1-u)
            best = np.inf
            centers = self.project(*self.wells.T,0)
            close = np.linalg.norm(centers[src]-seg[0,2:],axis=1)<150
            for s,t in zip(src[close],dst[close]):
                xy = self.wells[s]+u[...,None]*(self.wells[t]-self.wells[s])
                pred = self.project(xy[...,0],xy[...,1],lift)
                err = np.mean(np.sum((pred-seg[:,2:])**2,axis=2),axis=1)
                # A long unseen tail would itself have left a detectable patch.
                err += 9*(left.ravel()**2+right.ravel()**2)
                arg = err.argmin()
                if err[arg]<best:
                    best = err[arg]
                    flight = dict(kind="fly",t=float((a[arg,0]+b[arg,0]+1)/2/self.fps),
                                  src=int(s),dst=int(t))
            if best<10**2:
                yield flight

    def events(self):
        pens = list(self.pens())
        events = [*self.dips(), *self.turns(), *pens, *self.flights(pens)]
        return sorted(events,key=lambda e:e["t"])
