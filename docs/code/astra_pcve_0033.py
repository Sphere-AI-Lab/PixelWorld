"""Mass edit of the bowling shot. Coordinates are in pin-deck pixels and video frames."""
from pathlib import Path
import math
import numpy as np
import artifact_io

ROOT = Path(__file__).resolve().parent
R = 9.0
H = 16.0  # center of mass
G = 1.32
UP = np.array([0.,1.,0.])
PIN_I = 87.
# axial positions and radii of the contact surfaces
levels = np.array([0., .6, 2.,4.,7.,10.,12.,15.,18.,21.,24.,27.,30.,32.,34.,36.,37.,37.5])
widths = np.array([2.60,3.,3.55,4.3,5.,5.33,5.35,5.,4.35,3.32,2.44,2.43,3.32,3.48,3.31,2.42,1.55,.0])
def cross(a,b):
    x,y,z=a
    r,s,t=b
    return np.array([y*t-z*s, z*r-x*t, x*s-y*r])

class Body:
    def __init__(self, mass, point, inertia):
        self.m=mass
        self.p=np.array(point,float)
        self.v=np.zeros(3)
        self.axis=UP.copy()
        self.w=np.zeros(3)
        self.invI=1./inertia

    def impulse(self, arm, impulse):
        self.v+=impulse/self.m
        torque=cross(arm,impulse)
        self.w+=self.invI*torque
        if self.m==1.:
            # The pin spins more freely about its long axis.
            self.w+=((1/12.-self.invI)*(torque@self.axis))*self.axis

    def move(self,dt):
        self.p+=self.v*dt
        self.v[1]-=G*dt
        delta=dt*cross(self.w,self.axis)
        if self.m==1.:
            self.w+=(1.-12./PIN_I)*(self.axis@self.w)*delta
        self.axis+=delta
        self.axis/=np.linalg.norm(self.axis)

    def floor(self,dt,ball=False):
        if ball:
            arm=-R*UP
            mu,e=0.149,0.
        else:
            tilt=np.hypot(self.axis[0],self.axis[2])
            radial=(self.axis[1]*self.axis-UP)/max(tilt,1e-9)
            i=np.argmin((levels-H)*self.axis[1]-tilt*widths)
            arm=(levels[i]-H)*self.axis+widths[i]*radial
            mu,e=.258,.23
        overlap=-self.p[1]-arm[1]
        if overlap < -0.001: return
        self.p[1]+=overlap
        vel=self.v+cross(self.w,arm)
        if vel[1]>=0: return
        normal=-vel[1]*(1+(e if vel[1]<-.52 else 0.))/(1/self.m+(arm[0]**2+arm[2]**2)*self.invI)
        self.impulse(arm,normal*UP)
        slip=self.v+cross(self.w,arm)
        slip[1]=0.
        speed=np.linalg.norm(slip)
        if speed>1e-6:
            tangent=slip/speed
            lever=cross(arm,tangent)
            drag=min(speed/(1/self.m+lever@lever*self.invI),mu*normal)
            self.impulse(arm,-drag*tangent)

def impact(ball, pin, n, j):
    # Normal and tangential impulses at the common surface point
    a=n*R
    b=ball.p+a-pin.p
    relative=ball.v+cross(ball.w,a)-pin.v-cross(pin.w,b)
    tangent=relative-(relative@n)*n
    slip=max(1e-8,np.linalg.norm(tangent))
    tangent/=slip
    k=cross(b,tangent)
    friction=min(j*.097,slip/(3.5/ball.m+1.+k@k*pin.invI))
    impulse=j*n+friction*tangent
    ball.impulse(a,-impulse)
    pin.impulse(b,impulse)

profile=np.column_stack([np.r_[0.,widths],np.r_[0.,levels]-H])
edges=np.diff(profile,axis=0)
length_sq=(edges**2).sum(1)

def hit_test(ball,pin):
    # Closest point on the surface of revolution in the plane through the
    # symmetry axis and the sphere center. This includes grazing the neck.
    off=ball.p-pin.p
    h=off@pin.axis
    radial=off-h*pin.axis
    rho=np.linalg.norm(radial)
    if rho>R+5.37 or abs(h)>R+22: return
    radial/=max(rho,1e-9)
    vec=profile[:-1]-np.array([rho,h])
    t=np.clip(-(edges*vec).sum(1)/length_sq,0,1)
    diff=vec+t[:,None]*edges
    d2=(diff**2).sum(1)
    i=d2.argmin()
    d=math.sqrt(d2[i])
    if d<R:
        n=(diff[i,0]*radial+diff[i,1]*pin.axis)/d
        arm=ball.p+n*R-pin.p
        closing=n@(ball.v-pin.v-cross(pin.w,arm))
        if closing>0:
            lever=cross(arm,n)
            j=closing*(1+(.49 if closing>1. else 0.))/(1./ball.m+1.+pin.invI*(lever@lever))
            impact(ball,pin,n,j)

def motion(factor=0.2):
    # Fit the incoming velocity, first contact time, initial layout and
    # effective mass ratio from the observed approach and pin separation.
    m=3.0*factor
    ball=Body(m,[-.14,R,-9.82],.4*m*R*R)
    ball.v[:]=[-.008,0.,11.55]
    ball.w[0]=10.6/R
    pins=[Body(1.,[x,H,z],PIN_I) for x,z in [(-10.43,0.),(10.43,-.23),(.24,22.)]]
    # Solve both contacts together, including their coupling through the ball.
    normals=[]
    for pin in pins[:2]:
        n=pin.p-ball.p-(H-9.65)*UP
        normals.append(n/np.linalg.norm(n))
    N=np.array(normals)
    K=N@N.T/m
    for i,n in enumerate(normals):
        arm=ball.p+n*R-pins[i].p
        t=cross(arm,n)
        K[i,i]+=1.+t@t*PIN_I**-1
    impulses=np.linalg.solve(K,1.49*(N@ball.v))
    for i in [0,1]:
        impact(ball,pins[i],normals[i],impulses[i])
        # Floor reaction on the lower rim during the initial strike.
        p=pins[i]
        lift=.053*impulses[i]**2-p.v[1]
        rim=-2.75*normals[i]-H*UP
        p.impulse(rim,lift*UP)
    objects=[ball]+pins
    track={}
    dt=1./40
    for tick in range(1,2340):
        for o in objects:
            o.move(dt)
        for pin in pins:
            hit_test(ball,pin)
        ball.floor(dt,True)
        # Small rolling resistance on the polished surface.
        ball.v*=1-.005*dt
        ball.w*=1-.005*dt
        for p in pins:
            p.floor(dt)
            if p.p[1]<6.25 and p.axis[1]<.10:
                p.w*=1-.14*dt
                p.v*=1-.061*dt
            if p.axis[1]<0 and np.linalg.norm(p.v)<.095 and np.linalg.norm(p.w)<.014:
                p.w[:]=0.
                p.v[:]=0.
        if tick%40==12:
            track[38+tick//40]=[(o.p.copy(),o.axis.copy()) for o in objects]
    # The right pin bridges the lane edge. As its weight shifts past the
    # lip, the base rolls into the trough with the neck still supported.
    for t,pose in track.items():
        point,axis=pose[2]
        if point[0]>35.5:
            rise=min(1.,(point[0]-35.5)/3.9)
            roll=rise*rise*(3.-2.*rise)
            point[1]-=3.65*roll
            point[0]+=2.4*roll
            axis[1]+=.234*roll
            axis[:]/=np.linalg.norm(axis)
    return track

# Render just the deck with perspective rays. The pin profile consists of
# circular frusta. Use a shared distance buffer for the ball and the pins.
S=3
X0,Y0=552,349
W,L=176,99
F=1000.
CX,CY=639.78,288.
DECK=106.48
Y,X=np.mgrid[:L,:W]
X=X+X0
Y=Y+Y0

def trace(state,mirror=False):
    view=np.array([0., -DECK-5.7 if mirror else DECK, -F])
    depth=np.full((L*S,W*S),1.e6)
    img=np.zeros(depth.shape+(4,),np.float32)
    for k,(p,axis) in enumerate(state):
        zscale=F/(F+p[2])
        x=CX+p[0]*zscale
        y=CY+(view[1]-p[1])*zscale*(-1 if mirror else 1)
        hw=11 if k==0 else 25
        x1=max(0,int((x-hw-X0)*S))
        y1=max(0,int((y-hw-Y0)*S))
        x2=min(W*S,int((x+hw-X0)*S))
        y2=min(L*S,int((y+hw-Y0)*S))
        v,u=np.mgrid[y1:y2,x1:x2]
        dx=((u+.5)/S+X0-.5-CX)/F
        dy=(CY-((v+.5)/S+Y0-.5))/F*(-1 if mirror else 1)
        ray=np.stack([dx,dy,np.ones_like(dx)],axis=-1)
        o=view-p
        od=ray@o
        dd=1.+dx*dx+dy*dy
        oo=o@o
        buf=depth[y1:y2,x1:x2]
        color=img[y1:y2,x1:x2]
        if k==0:
            det=od*od-dd*(oo-R*R)
            t=(-od-np.sqrt(det.clip(0)))/dd
            vis=(det>=0)&(t<buf)
            n=(o+ray[vis]*t[vis,None])/R
            nx,ny,nz=n.T
            # The lane and the cool overhead lights reflected in blue resin.
            shade=.89+.14*(-nz)+.18*ny-.17*ny**2
            north=n@axis
            grain=np.sin(16*north+4*nx)*np.sin(10*nx+5*north)
            shine=16*np.exp(-((nx-.11)**2+(ny-.35)**2)/.046)
            shine+=14*np.exp(-((nx+.42)**2+(ny-.70)**2)/.04)
            sheen=shine+grain*7.
            light=1.-.00425*np.maximum(0,p[2]+6)
            rgb=(shade[:,None]*np.array([36,104,152])+np.array([-20,-4,7])+sheen[:,None])*light
            if mirror:
                rgb[:]=[91,110,137]
                rgb+=ny[:,None]*6.+grain[:,None]*3.
                rgb-=max(0,p[2])*.29
        else:
            # Exact ray/surface intersections in the rotated pin's local frame
            oh=o@axis
            dh=ray@axis
            a=dd-dh*dh
            b=od-dh*oh
            c=oo-oh*oh
            t=np.full_like(buf,1.e6)
            h0=levels-H
            for i,slope in enumerate(np.diff(widths)/np.diff(levels)):
                r0=widths[i]+slope*(oh-h0[i])
                A=a-(slope*dh)**2
                B=b-r0*slope*dh
                C=c-r0*r0
                D=B*B-A*C
                q=np.sqrt(D.clip(0))
                near=(-B-np.copysign(q,A))/A
                far=(-B+np.copysign(q,A))/A
                for dist in (near,far):
                    h=oh+dh*dist
                    mask=(D>=0)&(dist<t)&(h>=h0[i])&(h<h0[i+1])
                    t[mask]=dist[mask]
            base=(-H-oh)/np.where(abs(dh)>1.e-10,dh,1.e-10)
            cap=(base<t)&(a*base**2+2*b*base+c<=widths[0]**2)
            t[cap]=base[cap]
            vis=t<buf
            contact=o+t[vis,None]*ray[vis]
            h=contact@axis
            rad=contact-h[:,None]*axis
            normal=rad/np.maximum(np.linalg.norm(rad,axis=1,keepdims=True),1.e-7)
            slope=np.interp(h,h0,np.gradient(widths,levels))
            normal-=slope[:,None]*axis
            normal/=np.linalg.norm(normal,axis=1,keepdims=True)
            normal[cap[vis]]=-axis
            nx,ny,nz=normal.T
            height=contact[:,1]+p[1]
            z=contact[:,2]+p[2]
            atten=np.clip(1.-.00235*np.maximum(0,z-15),.42,1.)
            light=.93-.054*nz+.070*ny+.027*nx+.05*np.clip((height-15)/17,-1,1)
            light-=.10*np.exp(-np.maximum(height,0)*.45)
            light[cap[vis]]*=.92
            if k==3:
                light*=1.-.24*np.clip((z-23)/30,0,1)
            # Two narrow bands around the neck
            bands=(abs(h+H-24.4)<.58)|(abs(h+H-27.15)<.58)
            light[bands]*=.34
            spec=17*np.exp(-((nx-.22)**2+(ny-.48)**2)/.072)
            teal=np.exp(-((p[0]+contact[:,0]-37)/10.)**2)*.7
            rgb=(light*atten)[:,None]*np.array([142,158,156])+spec[:,None]
            rgb+=teal[:,None]*np.array([-12,10,11])
            if mirror:
                rgb=rgb*.93+np.array([9,8,4])
        buf[vis]=t[vis]
        color[vis,:3]=rgb
        color[vis,3]=1.
        if k==2 and p[0]>31:
            # Occlusion and reduced illumination within the dark return.
            px=p[0]+contact[:,0]
            py=p[1]+contact[:,1]
            mask=np.clip((px-36)/7.,0,1)*np.clip((8.-py)*.19,0,1)
            color[vis]*=(1.-.88*mask[:,None])
    return img.reshape(L,S,W,S,4).mean((1,3))

def blur(a,r):
    # Separable gaussian on floating point premultiplied samples
    k=int(np.ceil(3*r))
    w=np.exp(-.5*(np.arange(-k,k+1)/r)**2)
    w=(w/w.sum()).astype(np.float32)
    for axis in [0,1]:
        a=sum(wi*np.roll(a,i-k,axis=axis) for i,wi in enumerate(w))
    return a

def deck(plate,state):
    # Contact shadows on the lane beneath the pins and the rolling ball.
    ao=np.zeros((L,W))
    for i,(p,axis) in enumerate(state):
        parts=[(0,9)] if i==0 else [(-13,4),(-6,5.3),(0,4.5),(7,3),(16,3.3)]
        for along,r in parts:
            u,v,w=p+along*axis
            sc=F/(F+w)
            shadow=np.exp(-.5*(((X-(CX+u*sc))/(r*1.25))**2+((Y-(CY+DECK*sc+.8))/(1.2+r*.12))**2))
            ao=np.maximum(ao,shadow*.32*np.exp(-max(0,v-r)/8))
    wood=plate*(1-ao[...,None])
    reflection=trace(state,True)
    # Reduce contrast and soften the reflection in the oiled wood.
    # Modulation by wood grain and the reflected luminance of the boards.
    grain=(np.sin(3.2*X+.12*Y)+np.sin(.71*X+.14*Y)+np.sin(1.5*X-.19*Y))/3
    reflection=blur(reflection,1.05)
    reflection*=np.clip(1.+.19*grain[...,None],.80,1.12)
    reflection[:,:,3]=np.minimum(1.,reflection[:,:,3])
    blue=np.clip((reflection[:,:,2]-reflection[:,:,0])/38,0,1)
    reflection*=1.-.37*blue[...,None]
    strength=np.clip((Y-390)*.092,0,.84)*np.clip((443-Y)/9,0,1)
    strength*=np.clip((677+.33*(Y-394)-X)/4,0,1)
    strength*=np.clip((X-579+.57*(Y-394))/4,0,1)
    strength=strength[...,None]
    wood=wood*(1-strength*reflection[:,:,3:])+reflection[:,:,:3]*strength
    layer=blur(trace(state),.54)
    layer[:,:,:3]+=layer[:,:,3:]*grain[...,None]*2.2
    combined=wood*(1-layer[:,:,3:])+layer[:,:,:3]
    # Match the source's softer chroma sampling.
    change=combined-plate
    chroma=change-(change@np.array([.30,.59,.11]))[:,:,None]
    combined+=blur(chroma,1.00)-chroma
    return combined

def generate():
    with np.load(ROOT/'source_pixels.npz') as source:
        frames=source['rgb']
    crop=frames[:,Y0:Y0+L,X0:X0+W]
    # Empty regions of the fixed camera view before and after the original
    # impact together give the unobstructed pin deck, including reflected light.
    mix=np.clip((23.5-abs(X-639.5))/4,0,1)[...,None]
    plate=crop[0]*(1-mix)+crop[-1]*mix
    bound=np.clip(np.minimum.reduce([X-X0,X0+W-1-X,Y-Y0,Y0+L-1-Y])/5,0,1)[...,None]
    for frame,pose in motion(.2).items():
        dest=crop[frame-1]
        rendered=deck(plate,pose)
        dest[:]=np.clip(np.rint(dest*(1.-bound)+rendered*bound),0,255).astype(np.uint8)
    return frames

if __name__=='__main__':
    frames=generate()
    artifact_io.save(frames,ROOT)
