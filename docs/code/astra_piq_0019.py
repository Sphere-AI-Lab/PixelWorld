"""Render the tabletop roll with a calibrated pinhole camera. Dimensions in metres."""
from pathlib import Path
import math
import numpy as np
from PIL import Image, ImageFilter
import artifact_io

ROOT = Path(__file__).resolve().parent
ORIGINAL = np.asarray(Image.open(ROOT/'first_frame.png').convert('RGB'))
H,W = ORIGINAL.shape[:2]
def smooth(v):
    t = np.clip(v,0.,1.)
    return t*t*(3-2*t)
def blur(a,r):
    return np.asarray(Image.fromarray(a).filter(ImageFilter.GaussianBlur(r)),float)

def bare_table():
    # Rebuild the hidden area along the perspective lines of the grain.
    # Separate fine fibres from illumination and interpolate only low frequencies.
    y,x = np.mgrid[180:555,245:710]
    def oval(cx,cy,a,b,tilt):
        return np.hypot((x-cx)/a,(y-cy-tilt*(x-cx))/b)
    dist = np.minimum.reduce([oval(427,391,111,53,.018),
                   oval(515,371,80,77,-.02),oval(541,324,61,60,.06),
                   oval(540,394,89,62,-.32)])
    patch = ORIGINAL[y,x].astype(float)
    # Follow the fibre direction to another section of this same plank.
    sx = np.rint(x - (3340-x)*.082).astype(int)
    sy = np.rint(y + (y+960)*.082).astype(int)
    fine = ORIGINAL.astype(float)-blur(ORIGINAL,5.3)
    donor = fine[sy,sx]*1.03
    # Reject large features such as shadows and the pipe in the donor region.
    bad = (sx<228) & (sy>367)
    blend = smooth((228-sx[bad])/44)*smooth((sy[bad]-367)/42)
    donor[bad] = donor[bad]*np.sqrt(1-blend[:,None]) + fine[(y+105)[bad],(x+80)[bad]]*np.sqrt(blend[:,None])
    low = blur(ORIGINAL,6)[y,x]
    unknown = dist < 1.1
    u = low.copy()
    u[unknown] = np.column_stack([121+.107*(x[unknown]-431)+.099*(y[unknown]-380)+c
                                 for c in (2,0,-6)])
    # Solve the Dirichlet problem on a succession of grids.
    for s in (16,8,4,2,1):
        i,j = np.where(unknown)
        for _ in range(36):
            u[i,j] = .25*(u[i+s,j]+u[i-s,j]+u[i,j+s]+u[i,j-s])
    img = ORIGINAL.copy()
    alpha = smooth((1.16-dist)/.25)[...,None]
    img[y,x] = np.clip(np.rint(patch + alpha*(u+donor-patch)),0,255).astype(np.uint8)
    return img

def unit(v):
    return v/np.linalg.norm(v)

# Camera coordinates have y pointing down. Establish a frame on the table
# using the two taped corners and the known diameter of the ball.
F=1210.
R=.033
a=math.radians(47.7)
UP=np.array([0,-math.cos(a),-math.sin(a)])
def ray(x,y):
    return np.array([(x-640)/F,(y-360)/F,1.])
def screen(p):
    return (np.array([640,360])+p[:2]*F/p[2])
C0=ray(512.9,363.4)*(F*R/43.6)
CAM_HEIGHT=R-C0@UP
def tabletop(x,y,z=0):
    v=ray(x,y)
    return v*((z-CAM_HEIGHT)/(v@UP))
V=unit(tabletop(898,338)-tabletop(725,181))
U=np.cross(UP,V)
slope=.49
cos=1/math.sqrt(1+slope**2)
sin=cos*slope
S=cos*U+sin*UP
NORMAL=cos*UP-sin*U
BASE=tabletop(725,181)
TOE=(BASE-C0)@U-R*sin/(1+cos)
MOUTH=tabletop(94,558,.048)
def rot(n,theta):
    x,y,z=n
    K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+math.sin(theta)*K+(1-math.cos(theta))*(K@K)

# Use rolling inertia for a hollow rubber ball and rolling resistance
# on each surface. At the crease only the tangent momentum and spin survive.
inertia=.585
g=9.81
drag=.16
rampdrag=.355
speed=1.182
launch=math.sqrt(speed**2-2*drag*TOE)
t1=(speed-launch)/drag
impact=(inertia+cos)/(1+inertia)
v1=launch*impact
acc=g*sin/(1+inertia)
t2=t1+v1/(acc+rampdrag)
height_run=v1*(t2-t1)/2
t3=t2+math.sqrt(2*height_run/(acc-rampdrag))
v3=(t3-t2)*(acc-rampdrag)
v4=v3*impact
# Contact with the upper side of the circular lip. Resolve at the
# outer radius of the pipe, then account for brief slip after the rebound.
mouth_x=(MOUTH-C0)@U
mouth_y=(MOUTH-C0)@V
side_offset=-.051
lip=.048
radial=math.hypot(side_offset,.048-R)
d=radial-lip
normal_x=math.sqrt(1-(d/R)**2)
normal_y=side_offset/radial*d/R
xhit=mouth_x+R*normal_x-.0035  # small compression against the lip
in_speed=math.sqrt(v4*v4-2*drag*(TOE-xhit))
t4=t3+(v4-in_speed)/drag
yhit=mouth_y+side_offset
# Cross-slope speed is small. Allow for friction and the slight skew
# between the pipe and the ramp.
drift=yhit/(t4*.84)
def crosspath(t):
    return drift*t*(1-.16*t/t4)
hit_dir=np.array([normal_x,normal_y])
incident=np.array([-in_speed,.68*drift])
rebound=incident-1.696*(incident@hit_dir)*hit_dir
# Tangential friction at the stationary rim dissipates some topspin.
spin=np.array([-.64*in_speed,incident[1]])
slip=rebound-spin
skid_a=4.7
skid_time=inertia/(inertia+1)*np.linalg.norm(slip)/skid_a
change=-skid_a*slip/np.linalg.norm(slip)
roll=rebound+change*skid_time
rest_time=np.linalg.norm(roll)/drag
stop=t4+skid_time+rest_time
def travel(t):
    y=crosspath(t)
    if t<t1:
        return speed*t-drag*t*t/2,y,0.,0.
    if t<t3:
        dt=t-t2
        run=height_run-.5*(acc+(rampdrag if dt<0 else -rampdrag))*dt*dt
        b=t-t1
        hop=max(0,b*(.16-.5*g*cos*b))
        return TOE,y,run,hop
    if t<t4:
        b=t-t3
        hop=max(0,b*(.176-.5*g*b))
        return TOE-b*(v4-.5*drag*b),y,0.,hop
    dt=min(t-t4,skid_time)
    p=np.array([xhit,yhit])+rebound*dt+.5*change*dt*dt
    dt=np.clip(t-t4-skid_time,0.,rest_time)
    p+=roll*dt*(1-.5*dt/rest_time)
    return p[0],p[1],0.,0.

def position(t):
    x,y,r,h=travel(t)
    return C0+x*U+y*V+r*S+h*(NORMAL if r>0 else UP)

# Transport the cover (and its seam) in 3D. The spin can differ from the
# translation during the brief sliding phase after the impact.
def frame_at_start():
    front=unit(-C0)
    right=unit(np.cross(front,[0,1,0]))
    down=np.cross(right,front)
    n=unit(.355*right+.47*down+.812*front)
    t=unit(.82*right-.57*down)
    b=unit(np.cross(t,n))
    t=np.cross(n,b)
    return np.stack([.8*n+.6*b,t,.6*n-.8*b],axis=1)

def orientations():
    f=frame_at_start()
    result=[f]
    dt=1/2400
    for index in range(1,math.ceil(stop/dt)+2):
        tm=(index-.5)*dt
        x0,y0,q0,_=travel(tm-dt*.5)
        x1,y1,q1,_=travel(tm+dt*.5)
        n=NORMAL if t1<=tm<t3 else UP
        movement=(x1-x0+q1-q0)*U+(y1-y0)*V
        if t4<=tm<t4+skid_time:
            vv=spin-change*(tm-t4)/inertia
            movement=dt*(vv[0]*U+vv[1]*V)
        turn=-(movement@U)*V-(movement@V)*np.cross(V,n)
        length=np.linalg.norm(turn)
        if length>1e-10:
            f=rot(turn/length,length/R)@f
        result.append(f)
    return np.array(result)
ORIENT=orientations()

def pose(t):
    h=np.clip(2400*t,0,len(ORIENT)-1.01)
    i=int(h)
    return ORIENT[i]+(h-i)*(ORIENT[i+1]-ORIENT[i])

# Static geometry of the two receiving surfaces, in camera coordinates.
def surfaces(x,y):
    rays=np.stack([(x-640)/F,(y-360)/F,np.ones_like(x)],axis=-1)
    xyz=rays*(-CAM_HEIGHT/(rays@UP))[...,None]
    ramp=(y<181+(x-725)*.9076)&(y>181-.844*(x-725))&(y<338-.893*(x-898))
    xyz[ramp]=rays[ramp]*((BASE@NORMAL)/(rays[ramp]@NORMAL))[:,None]
    # No tabletop shading on the pipe, sofa or block
    valid=(y>286-.379*x)&((x>71+.345*(y-484))|(y<509-.342*x))&((x<1104)|(y>195)|ramp)
    return xyz,ramp,valid
LIGHTS=[C0+.65*(1.49*U+1.01*V+UP),C0+.84*(-1.39*U+1.36*V+UP)]

def shadows(img,t,c):
    # Sample on a finer-than-penumbra grid, interpolate the light field,
    # then modulate the original full resolution fibres of the wood.
    u,v=np.rint(screen(c)).astype(int)
    x0,x1=max(0,u-338),min(W,u+193)
    y0,y1=max(0,v-189),min(H,v+172)
    y,x=np.mgrid[y0:y1:2,x0:x1:2].astype(np.float32)
    points,ramp,valid=surfaces(x,y)
    points=points.astype(np.float32)
    delta=(c.astype(np.float32)-points)/R
    rr=np.sum(delta**2,axis=2)
    f=1.
    for i,l in enumerate(LIGHTS):
        light=(l.astype(np.float32)-points)
        lam=np.sum(delta*light,axis=2)
        dd=lam*lam/np.sum(light*light,axis=2)
        radial=np.sqrt(np.maximum(0,rr-dd))
        softness=.126+.138*np.sqrt(dd)
        shadow=smooth(.5+.5*(1.-radial)/softness)*smooth(lam*6)
        if i==0:
            strength=np.where(ramp,.176,.274)
        else:
            strength=np.where(ramp,.284,.21)
        f=f*(1-shadow*strength)
    # Occlusion and reflected fluorescent colour closest to the contact.
    near=np.maximum(rr-1,0)
    f=f*(1-.42*np.exp(-near*3.9)-np.where(ramp,.30,.14)*np.exp(-near*.94))
    tint=np.exp(-near*.354)*np.where(ramp,.34,.95)*smooth((points[...,0]-c[0])/R+.35)*smooth((f-.46)/.40)
    loss=(1.-f)*valid
    tint=tint*valid
    # Smooth penumbra over the camera's integration time.
    p0=screen(position(max(0,t-.01)))
    p1=screen(position(t+.01))
    def expand(field):
        sy=np.arange(y1-y0)*.5
        sx=np.arange(x1-x0)*.5
        # Mild low-pass on the shadows for extended sources.
        k=.115*np.linalg.norm(p0-p1)+1.1
        if k>1.:
            src=Image.fromarray(np.uint8(np.clip(field,0,1)*255+.5))
            field=np.array(src.filter(ImageFilter.GaussianBlur(.5*k)),np.float32)/255
        out=Image.fromarray(field.astype(np.float32)).resize((len(sx),len(sy)),Image.Resampling.BILINEAR)
        return np.asarray(out)
    loss=expand(loss)
    tint=expand(tint)
    region=img[y0:y1,x0:x1]
    for j,(mult,add) in enumerate(zip((.83,1.,1.1),(16,34,11))):
        region[...,j]=np.clip(region[...,j]*(1-loss*mult)+add*tint+.5,0,255)

rng=np.random.default_rng(3925)
# Two scales of mottling anchored in the rolling ball's material coordinates.
NAP=rng.normal(size=(128,128,128)).astype(np.float32)
def noise(q,scale):
    ix,iy,iz=np.moveaxis((q*scale+64).astype(np.int32),-1,0)
    return NAP[ix%128,iy%128,iz%128]

def sphere(cx,cy,t):
    c=position(t)
    o=screen(c)
    r=F*R/c[2]
    front=unit(-c)
    right=unit(np.cross(front,[0,1.,0]))
    down=np.cross(right,front)
    # Ray/sphere intersection parameterized on the tangent plane.
    x=(cx-o[0])/r
    y=(cy-o[1])/r
    localray=np.stack((x,y,np.zeros_like(x)),axis=-1)
    k=1/(1-(localray@front)*(R/np.linalg.norm(c)))
    x=(localray@right)*k
    y=(localray@down)*k
    rr=x*x+y*y
    radius=np.sqrt(rr)
    z=np.sqrt(np.maximum(0.,1.-rr))
    norm=np.stack([x,y,z],axis=-1)
    # Correct the intersection for the finite camera distance.
    norm[...,:2]*=(1.-z*R/np.linalg.norm(c))[...,None]
    norm[...,2]=np.sqrt(np.maximum(0.,1-norm[...,0]**2-norm[...,1]**2))
    mat=(np.array([right,down,front])@pose(t)).astype(np.float32)
    q=norm@mat
    fine=noise(q,54)
    coarse=noise(q,19)
    alpha=smooth(.5+(1.0006-radius)*r/3.25+.17*fine)
    # The seam is a closed spherical curve with a pair of opposing lobes.
    u,v,w=np.moveaxis(q,-1,0)
    D=.9375*(u*u-v*v)
    mag=np.sqrt(np.maximum(.6,1+3.515625*(u*u+v*v)-(w-2*D)**2))
    dist=np.abs((w-D)/mag+.005*fine)
    seam=smooth((.067-dist)/.041)
    groove=np.exp(-((dist-.052)/.018)**2)
    # Broad softbox key, warm ambient fill and diffuse response of the felt.
    right_light=np.exp(-((x-.51)**2/.29+(y+.085)**2/.43))
    ylow=smooth((y-.16)*1.3)
    shade=155+54*z+27*x+9*y+22*right_light-1*ylow
    shade+=5.6*fine+2.6*coarse-10*groove
    shade-=smooth((420-o[0])/250)*(10-20*x-14*z+11*y)
    shade-=smooth((o[0]-795)/90)*(9*y+7*(1-z))
    shade-=8*smooth((radius-.84)/.17)
    brightness=1+.028*smooth((o[0]-515)/340)-.258*smooth((510-o[0])/405)
    shade*=brightness
    red=.724*shade+12*brightness
    blue=shade*.219+7*brightness+24*right_light+fine*2
    green=shade
    red+=(.864*shade-red)*seam
    blue+=(.70*shade-blue)*seam
    green-=.042*shade*seam
    col=np.stack((red,green,blue),axis=-1)
    return np.concatenate((col*alpha[...,None],alpha[...,None]*255),axis=-1)

def render(bg,t):
    img=bg.copy()
    c=position(t)
    shadows(img,t,c)
    u,v=np.rint(screen(c)).astype(int)
    x0,x1=max(0,u-86),min(W,u+86)
    y0,y1=max(0,v-85),min(H,v+85)
    y,x=np.mgrid[y0:y1,x0:x1].astype(np.float32)
    dt=.020
    count=17 if t<stop+.01 else 1
    acc=np.zeros((*x.shape,4),np.float32)
    for ti in t+dt*((np.arange(count)+.5)/count-.5):
        acc+=sphere(x,y,ti)
    acc/=count
    # Blur in premultiplied space. Treat each channel independently.
    speed_px=np.linalg.norm(screen(position(t+.01))-screen(position(t-.01)))
    sigma=.92+min(1,speed_px/30)*.93
    for i in range(4):
        acc[...,i]=blur(np.uint8(np.clip(acc[...,i]+.5,0,255)),sigma)
    alpha=acc[...,3:]/255.
    rgb=img[y0:y1,x0:x1]*(1-alpha)+acc[...,:3]
    grain=np.random.default_rng(122+int(t*24)).normal(size=x.shape).astype(np.float32)
    rgb+=grain[...,None]*alpha*1.35
    img[y0:y1,x0:x1]=np.uint8(np.clip(rgb+.5,0,255))
    return img

def main():
    bg=bare_table()
    frames=[ORIGINAL]
    for i in range(1,120):
        t=i/24.
        if t>stop+.06:
            frames.append(frames[-1])
        else:
            frames.append(render(bg,t))
    artifact_io.save(frames,ROOT)

if __name__ == '__main__':
    main()
