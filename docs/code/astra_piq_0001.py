"""Render the drop in the fixed camera of first_frame.png. Time is in 24 Hz frames."""
from pathlib import Path
import sys
import math
from math import sin, cos, pi, exp, sqrt
root = Path(__file__).resolve().parent
sys.path.append(str(root / '.tmp/pylibs'))
import numpy as np
from PIL import Image, ImageFilter
import artifact_io

source = np.array(Image.open(root/'first_frame.png').convert('RGB'))
F = np.float32
rng = np.random.default_rng(82716)

def clip(x):
    return np.clip(x, 0., 1.)

def ramp(x):
    u = clip(x)
    return u*u*(3-2*u)

def rgb(x):
    return np.uint8(np.clip(x+.5,0,255))

def clean_wall():
    # Fit the local illumination from the visible wall around each falling object.
    wall = source.copy()
    for i,(cx,cy,w,h) in enumerate(((421,164,88,81),(1080,242,52,92))):
        area=wall[cy-h:cy+h,cx-w:cx+w]
        Y,X=np.mgrid[-h:h,-w:w].astype(F)
        if i==0:
            d=np.hypot(X,np.maximum(abs(Y)-11,0))-61
            valid=(d>6)&(Y>-78)&((abs(X)<53)|(Y>-15))&(area[...,0]>120)
        else:
            d=np.maximum(abs(X-.034*Y)-23,abs(Y)-72)
            valid=d>7
        x=X/w
        y=Y/h
        A=np.stack((x*0+1,x,y,x*x,x*y,y*y),-1)
        coef=np.linalg.lstsq(A[valid],area[valid].astype(F),rcond=None)[0]
        base=A@coef
        grain=rng.normal(size=(h//2+1,w//2+1,3)).astype(F)
        base+=grain.repeat(4,0).repeat(4,1)[:2*h,:2*w]*.85
        base+=rng.normal(size=(*X.shape,1))*.48
        a=ramp((6-d)/5.)[...,None]
        if i==0:
            # Keep the blue tips where they come close to the blurred outline.
            blue=area[...,2].astype(F)-area[...,0].astype(F)
            a*=1-(ramp((abs(X)-49)/5)*ramp((-Y-23)/9)*ramp((blue-10)/8))[...,None]
        area[:]=rgb(area*(1-a)+base*a)
    return wall

wall=clean_wall()

def blend_curve(a,b,da,db,t,dt):
    """Hermite interpolation, derivatives in pixels or radians per frame."""
    u=min(max(t/dt,0.),1.)
    return a+(b-a)*u*u*(3-2*u)+dt*u*(1-u)*(da*(1-u)-db*u)

def impact_time(y0, y1, v, g):
    return (sqrt(v*v+2*g*(y1-y0))-v)/g

# Relative world coordinates, with Y down and Z toward the lens.
def Rx(a):
    return np.array([[1,0,0],[0,cos(a),-sin(a)],[0,sin(a),cos(a)]],F)
def Ry(a):
    return np.array([[cos(a),0,sin(a)],[0,1,0],[-sin(a),0,cos(a)]],F)
def Rz(a):
    return np.array([[cos(a),-sin(a),0],[sin(a),cos(a),0],[0,0,1]],F)

R=60.25
sa=.292
ca=sqrt(1-sa*sa)
Ba=math.asin(sa)
bgx,bgy=430.,585.
bv,bg=46.5,29.4
tb=impact_time(163.6,bgy-ca*R,bv,bg)
def ball(t):
    # Dynamic compression and recovery of the filling at each contact.
    s=t-tb
    g=bg/ca
    drift=0.
    depth=0.
    press=0.
    if s<0:
        yy=163.6+t*(bv+.5*t*bg)
        x=421+1.55*t+.009*(yy-163.6)
        z=0.
        h=(yy-bgy)/ca+R
    else:
        rebound=56.
        f1=1.74
        land=f1+(rebound+sqrt(rebound**2-2*g*10))/g
        if s<.625:
            h=blend_curve(0,58,(bv+tb*bg)/ca,0,s,.625)
            depth=h
            press=ramp(s/.53)
        elif s<f1:
            h=blend_curve(58,16,0,-rebound,s-.625,f1-.625)
            depth=h
            press=ramp((f1-s)/1.115)
        elif s<land:
            dt=s-f1
            h=16-rebound*dt+.5*g*dt**2
            depth=5.9+10.1*exp(-dt*1.66)-4.5*sin(3*dt)*exp(-dt*1.4)
        else:
            dt=s-land
            if dt<.62:
                h=blend_curve(6.,24.,rebound-g*(2*rebound/g-(land-f1)),0,dt,.62)
            elif dt<1.95:
                h=blend_curve(24.,6.,0,0,dt-.62,1.33)
            else:
                q=dt-1.95
                h=11.3-6.9*cos(q*2.95)*exp(-q*1.24)+1.6*exp(-q*.27)
                h+=2.25*(1-exp(-q/27))
            depth=h
            press=.28*ramp((h-10)/14)
        v=4.65
        if s<1.3:
            drift=blend_curve(0,-2.,2.95,-v,s,1.3)
        elif s<land:
            drift=-2.-v*(s-1.3)
        else:
            dt=s-land
            drift=-2.-v*(land-1.3)-v*4.05*(1-exp(-dt/4.05))+3.2*dt**2/20*exp(2-dt/2.2)*.23
            drift-=1.6*(1-exp(-dt/22))
        x=bgx+drift
        z=-.38*drift
        yy=bgy-.059*drift+sa*z+ca*(h-R)
    roll=-.069*min(t,tb)+drift/R
    angle=.03*min(t,tb)-z/R
    # Perspective changes the visible hemisphere during the fall.
    rotation=Rz(roll)@Rx(angle-.24*clip((yy-163.6)/365))@Ry(.036*min(t,tb)+.045*min(max(s,0),3.))
    return dict(x=x,y=yy,z=ca*z+sa*(R-h),rot=rotation,r=R+.8*clip((yy-164)/360),
                h=h,depth=depth,px=x,pz=z,press=press,s=s,drift=drift)

# Rectangular prism in local coordinates. The bottom corner becomes a pivot on
# the second contact. The long axis and transverse axes are rotated together.
halves=np.array([16.8,58.5,12.7],F)
gx,gy=1086.,555.
sb=.256
cb=sqrt(1-sb*sb)
beta=math.asin(sb)
v0,grav=66.,27.4
tc=impact_time(241.2,496.9,v0,grav)

def cuboid(t):
    s=t-tc
    fall=max(0,s)
    # Tipping angle, then a short, damped rocking motion on the broad face.
    a0=.042+.024*tc
    pivot=4.54
    flat=8.24
    rest=pi/2-.056
    if s<0:
        angle=.042+.024*t
    elif s<pivot:
        angle=blend_curve(a0,.565,.024,.153,s,pivot)
    elif s<flat:
        angle=blend_curve(.565,rest,.153,.50,s-pivot,flat-pivot)
    else:
        q=s-flat
        angle=rest+.079*sin(2.52*q)*exp(-.85*q)
    yaw=.523-.009*min(t,tc)-.14*ramp((s-.55)/7.8)
    lean=.013+.041*ramp((s+.1)/3.)-.045*ramp((s-pivot)/3.7)
    M=Ry(yaw)@Rx(lean)@Rz(-angle)
    # Track the corner that bears the load in the plane of the tip.
    corner=M@np.array([-halves[0],halves[1],0],F)
    dip=0.
    second=0.
    if s<0:
        y=241.2+t*(v0+.5*grav*t)
        x=1080.5+1.65*t+.005*(y-241)
        zz=0.
        hh=(y-gy)/cb
        cam=-.04+(beta+.04)*clip((y-241)/256)
    else:
        cam=beta
        if s<.69:
            dip=blend_curve(0,54,141,0,s,.69)
            floor=dip
        elif s<1.91:
            dip=blend_curve(54,13,0,-40,s-.69,1.22)
            floor=dip
        elif s<pivot:
            dt=s-1.91
            floor=blend_curve(13,5,-40,36,dt,pivot-1.91)
            dip=4.9+8.1*exp(-2.3*dt)
        elif s<flat:
            dt=s-pivot
            if dt<.6:
                dip=blend_curve(5,17,36,0,dt,.60)
            else:
                dip=9+8*cos((dt-.6)*2.65)*exp(-(dt-.6)*1.55)
            floor=dip
        else:
            dt=s-flat
            creep=1.05*(1-exp(-dt/24))
            dip=5.2+3.8*exp(-dt*1.3)-2.8*sin(2.65*dt)*exp(-dt*1.27)+creep
            second=5.8*(1-exp(-dt*2))+16.8*sin(2.5*dt)*exp(-dt*1.18)+creep
            floor=dip
        if s<pivot:
            x=gx+blend_curve(0,-4.6,2.85,-4.25,s,pivot)
            zz=blend_curve(0,5.,.25,1.5,s,pivot)
            hh=-60.15+floor+(60.15-corner[1])*ramp((s-2.)/(pivot-2.))
        else:
            # Position relative to the planted edge
            px=1098.25-6.55*ramp((s-pivot)/3.7)
            pz=.8-1.65*ramp((s-pivot)/3.7)
            x=px-corner[0]
            zz=pz-corner[2]
            hh=floor-corner[1]
            if s>=flat:
                dt=s-flat
                hh+=.5*(second-dip+9.*exp(-dt*2.))
                x-=2.8*(1-exp(-dt*1.25))
        y=gy+cb*hh+sb*zz
    mid=M[:,1]*halves[1]
    lowx=x+mid[0]
    lowz=zz+mid[2]
    highx=x-mid[0]
    highz=zz-mid[2]
    return dict(x=x,y=y,z=-sb*hh+cb*zz,rot=Rx(-cam)@M,s=s,angle=angle,depth=dip,other=second,
                px=lowx,pz=lowz,h=hh+mid[1],xx=highx,zz=highz,top=hh-mid[1],yaw=yaw)

def gaussian(dx,dz,a,b):
    return np.exp(-.5*((dx/a)**2+(dz/b)**2))

class Bed:
    def __init__(self,left):
        self.left=left
        if left:
            x0,x1,y0=181,667,467
            self.s,self.c=sa,ca
            gx0,gy0,slope=bgx,bgy,-.059
        else:
            x0,x1,y0=825,1280,425
            self.s,self.c=sb,cb
            gx0,gy0,slope=gx,gy,.060
        self.x0,self.y0=x0,y0
        self.base=wall[y0:,x0:x1]
        self.Y,self.X=np.mgrid[y0:720,x0:x1].astype(F)
        self.yline=self.Y[:,0].copy()
        self.plane=gy0+slope*(self.X-gx0)
        self.Z=(self.Y-self.plane)/self.s
        self.w=ramp((self.Y-y0)/35)*ramp((self.X-x0)/41)*ramp((720-self.Y)/24)
        if left:
            self.w*=ramp((x1-self.X)/44)

    def shade_ball(self,p):
        x=self.X-p['px']
        z=self.Z-p['pz']
        d=p['depth']
        load=clip(d/53)
        h=max(0,-p['h'])
        # Displacement is distributed over a much larger area than the contact.
        k=43+16*load
        r2=x*x+z*z
        wide=np.exp(-r2/(2*(83+17*load)**2))
        disp=d*(.7*np.exp(-r2/(2*k*k))+.38*wide-.08*np.exp(-r2/32000))
        # Wrinkles fan out into the cover at the rim of the dimple.
        r=np.sqrt(r2+1)
        theta=np.arctan2(z,x)
        pleat=np.sin(13*theta+r*.018)+.56*np.cos(22*theta-.04*r)+.35*np.cos(34*theta+r*.015)
        fold=np.exp(-((r-82)/44)**2)*pleat*(.25+.75*ramp((r-14)/25))
        disp+=fold*(.024*d)*(.45+.55*load)
        # Diffuse contact, penumbra from a large frontal light, and occlusion
        # deep in the dent.  These are applied on the cloth before projection.
        shadow=.32*exp(-h/110)*gaussian(x-38-h*.26,z+42+h*.66,74+.4*h,95+.51*h)
        shadow+=.34*exp(-h/33)*gaussian(x-6,z+5,54+.17*h,55+.18*h)
        shadow+=.29*exp(-h/9)*gaussian(x,z,29+load*17,33+load*13)
        shadow+=.073*load*wide
        return disp, shadow, fold*load

    def shade_block(self,p):
        x=self.X-p['px']
        z=self.Z-p['pz']
        # A narrow first impression, followed by distributed pressure when flat.
        d=p['depth']
        yaw=p['yaw']
        u=-x*cos(yaw)+z*sin(yaw)
        v=x*sin(yaw)+z*cos(yaw)
        f=ramp((p['s']-4.)/1.1)
        a=ramp((p['s']-7.6)/1.13)
        off=13*f*(1-a)
        t=u-off
        h=max(0,-p['h']-16.8*sin(p['angle']))
        tip=d*(.67*gaussian(t,v,30,29)+.42*gaussian(t,v,63,64)-.09*gaussian(t,v,100,95))
        far=p['other']
        line=(d+(far-d)*clip(u/117))*gaussian(u-np.clip(u,6,111),v,26,32)
        disp=tip*(1-a)+line*a
        r2=t*t+v*v
        fold=np.sin(11*np.arctan2(v,t)-.032*np.sqrt(r2+1))*np.exp(-((np.sqrt(r2+1)-58)/33)**2)
        disp+=d*(1-a)*fold*.029
        # Integrate the penumbra over the length of the prism.
        reach=max(p['px']-p['xx'],0)/cos(yaw)
        foot=u-np.clip(u,0,reach)
        edge=gaussian(foot,v,18-9*a,17)
        rise=max(0,p['h']-p['top'])
        sep=h+rise*clip((u-off-6)/max(12,reach))
        shadow=(.56-.085*a)*np.exp(-sep/21)*edge+.18*np.exp(-sep/47)*gaussian(foot,v,33-13*a,31)
        shadow+=.235*exp(-h/94)*gaussian(foot+18+.23*h,v+32+.43*h,42+.4*h,62+.45*h)
        shadow+=.15*clip(d/47)*gaussian(t,v,44,48)
        return disp, shadow, fold*(d/52)*(1-a)

    def draw(self,p):
        if self.left:
            disp,shade,fold=self.shade_ball(p)
        else:
            disp,shade,fold=self.shade_block(p)
        disp*=self.w
        # Project the height field. In a folded-over part use the front branch,
        # which also hides the submerged part of the falling object.
        proj=self.Y+self.c*disp
        proj=np.minimum.accumulate(proj[::-1],0)[::-1]
        src_y=np.empty_like(proj)
        if p['depth']>.001:
            for k in range(proj.shape[1]):
                src_y[:,k]=np.interp(self.yline,proj[:,k],self.yline)
        else:
            src_y[:]=self.Y
        zbuf=(src_y-self.plane)*self.c/self.s-(self.Y-src_y)*self.s/self.c
        sy=disp[2:]-disp[:-2]
        sx=disp[:,2:]-disp[:,:-2]
        lighting=np.zeros_like(self.Y)
        lighting[1:-1]+=sy*(.5*self.s*.36)
        lighting[:,1:-1]-=sx*.5*.16
        lighting+=fold*.042
        # Soft fabric picks up a small amount of reflected color.
        shade=clip(shade)*self.w
        mul=np.maximum(.123,(1-shade)*(1+lighting))
        color=self.base*mul[...,None]
        color[...,0]+=shade*(6 if self.left else 17)
        color[...,2]-=shade*(3 if self.left else 6)
        idx=np.clip(src_y-self.y0,0,len(self.yline)-1)
        i=idx.astype(np.int32)
        j=np.arange(i.shape[1])
        frac=(idx-i.astype(F))[...,None]
        result=color[i,j]*(1-frac)+color[np.minimum(i+1,len(color)-1),j]*frac
        return result,zbuf

left=Bed(True)
right=Bed(False)
# Deterministic texture attached to the ball and the wood, sampled in local space.
grain=rng.normal(size=(256,256)).astype(F)
grain2=rng.normal(size=(256,256)).astype(F)

def noise(x,y,tex=grain):
    i=np.floor(x).astype(np.int32)
    j=np.floor(y).astype(np.int32)
    a=x-i.astype(F)
    b=y-j.astype(F)
    return ((tex[j&255,i&255]*(1-a)+tex[j&255,(i+1)&255]*a)*(1-b)+
            (tex[(j+1)&255,i&255]*(1-a)+tex[(j+1)&255,(i+1)&255]*a)*b)

def felt(p,X,Y):
    r=p['r']
    dx=X/(r*(1+.018*p['press']))
    dy=Y/(r*(1-.036*p['press']))
    rad2=dx*dx+dy*dy
    alpha=clip(.5+(1-rad2)*r*.5)
    dz=np.sqrt(clip(1-rad2))
    a,b,c=p['rot'].T
    u=dx*a[0]+dy*a[1]+dz*a[2]
    v=dx*b[0]+dy*b[1]+dz*b[2]
    w=dx*c[0]+dy*c[1]+dz*c[2]
    g1=noise((u+.32*w)*47,(v-.16*w)*47)
    g2=noise((u-.27*w)*17,(v+.24*w)*17,grain2)
    fine=noise((u+.5*w)*71,(v+.22*w)*69,grain2)
    # Spherical coordinates about the transverse axis of the tennis seam.
    cs=np.sqrt(np.maximum(.0001,1-u*u))
    sn=v/cs
    co=w/cs
    latitude=-.22*co+.278*sn+.133*(co*co-sn*sn)-.152*sn*co-.137
    phi=np.arctan2(v,w)
    latitude+=.022*np.cos(4.7*phi)-.020*np.sin(4*phi)
    delta=(np.arcsin(np.clip(u,-1,1))-latitude)*r+g1*.37
    piping=clip(2.44-abs(delta))
    welt=np.exp(-((abs(delta)-2.78)/1.10)**2)
    clear=ramp((p['y']-163)/286)
    warm=(.82*clear+.18*ramp((p['y']-166)/76))
    # Diffuse, broad overhead fill, and warm reflected light from the cushion.
    front=clip(.52*dz-.29*dx+.62*dy+.14)
    val=4.9*front-3*dx+11*dy+5*dz
    val+=warm*(12-9*dy-6*dx+5*dz)
    val+=5.6*g1+2.9*g2+8*fine+5.6*(1-dz)**3
    col=np.empty((*X.shape,3),F)
    col[...,0]=30.5+val
    col[...,1]=11.2+.59*val
    col[...,2]=4.5+.4*val
    col+=piping[...,None]*(61+12*dy+13*warm+26*dz+9*g2)[...,None]
    col-=welt[...,None]*5
    contact=clip(1+p['h']/63)
    dark=(1-.54*contact*ramp((dy-.34)/.64)-.12*p['press']*ramp((dy+.1)/.85))
    return col*dark[...,None],alpha,p['z']+r*dz

def wood(p,X,Y):
    # Intersect a camera ray with the six planes of the rotated solid.
    M=p['rot']
    front=np.full_like(X,1e4)
    back=-front
    face=np.zeros_like(X,dtype=np.int32)
    for j in range(3):
        r=M[:,j]
        sl=X*r[0]+Y*r[1]
        div=r[2] if abs(r[2])>.00001 else .00001
        end=(np.copysign(halves[j],div)-sl)/div
        start=(-np.copysign(halves[j],div)-sl)/div
        face[end<front]=j
        front=np.minimum(front,end)
        back=np.maximum(back,start)
    alpha=(front>=back).astype(F)
    fz=np.clip(front,-70,70)
    coords=[M[0,j]*X+M[1,j]*Y+M[2,j]*fz for j in range(3)]
    edge=np.full_like(X,80.)
    for j in range(3):
        edge=np.minimum(edge,np.where(face!=j,halves[j]-abs(coords[j]),80))
    alpha*=clip(edge+.60)
    colors=np.empty((3,3),F)
    # Face-dependent brightness is determined by the camera-space normal.
    fall=ramp((p['y']-245)/245)
    for j in range(3):
        nx,ny,nz=M[:,j]*np.sign(M[2,j])
        intensity=88+44*nz+4*nx-10*ny+fall*(20+15*nx+10*ny)
        if j==1:
            intensity-=8
        colors[j]=[intensity,18+.24*(intensity-106)+fall*10,5+fall*4]
    col=colors[face]
    tex=noise(coords[0]*.57+coords[2]*.5,coords[1]*.094)
    detail=noise(coords[0]*.78+coords[2]*.93,coords[1]*.76,grain2)
    tint=tex*2.6+detail*3.2+coords[1]*.091+8*np.exp(-((edge-1.1)/.62)**2)
    col+=tint[...,None]*np.array([1,.65,.48],F)
    col[...,2]+=np.where(face==0,6,0)
    dark=1-.32*ramp((Y+p['y']-gy-.06*(X+p['x']-gx)+12)/28)
    return col*dark[...,None],alpha,p['z']+front

def expose(t,bed):
    isball=bed.left
    p=ball(t) if isball else cuboid(t)
    radius=71
    bx,by=round(p['x']),round(p['y'])
    x0,x1=bx-radius,bx+radius
    y0,y1=by-radius,by+radius
    ystart=min(y0,bed.y0)
    im=wall[ystart:,bed.x0:bed.x0+bed.X.shape[1]].astype(F)
    cloth,z=bed.draw(p)
    im[bed.y0-ystart:]=cloth
    Y,X=np.mgrid[y0:y1,x0:x1].astype(F)
    col,alpha,depth=(felt if isball else wood)(p,X-p['x'],Y-p['y'])
    if y1>bed.y0:
        yi=max(0,bed.y0-y0)
        zi=max(0,y0-bed.y0)
        dz=depth[yi:]-z[zi:zi+len(depth)-yi,x0-bed.x0:x1-bed.x0]
        alpha[yi:]*=ramp(dz/5.+.5)
    # Defocus on premultiplied color prevents a bright outline on the silhouette.
    layer=np.dstack((col*alpha[...,None],alpha*255))
    blurred=np.array(Image.fromarray(rgb(layer)).filter(ImageFilter.GaussianBlur(1.18 if isball else 1.36)),F)
    dest=im[y0-ystart:y1-ystart,x0-bed.x0:x1-bed.x0]
    dest[:]=dest*(1-blurred[...,3:4]/255)+blurred[...,:3]
    return im

def render(n,bed):
    # Integrate a 1/60 s exposure. Use extra time samples through the impacts.
    speed=(0,62,95,135,115,52,41,14,30,43,16,7,6,4) if bed.left else (0,80,110,95,55,38,24,48,27,26,38,46,15,8)
    count=max(1,math.ceil((speed[n] if n<len(speed) else 0)*.40/3.25))
    steps=n+((np.arange(count)+.5)/count-.5)*.4
    total=wall[:,bed.x0:bed.x0+bed.X.shape[1]].astype(F)*count
    for t in steps:
        piece=expose(float(t),bed)
        total[-len(piece):]+=piece-wall[-len(piece):,bed.x0:bed.x0+bed.X.shape[1]]
    # Fine sensor texture on the moving surfaces, after shutter integration.
    result=total/count
    p=ball(n) if bed.left else cuboid(n)
    cx=int(p['x'])-bed.x0
    cy=int(p['y'])
    patch=result[cy-90:cy+90,cx-90:cx+90]
    confidence=ramp((99-patch[...,1])/59)
    rand=np.random.default_rng(n+(1000 if bed.left else 2000))
    speckle=rand.normal(size=(180,180)).astype(F)
    mottling=rand.normal(size=(45,45,3)).astype(F).repeat(4,0).repeat(4,1)
    patch+=confidence[...,None]*(speckle[...,None]*1.25+mottling*.94)
    return rgb(result)

def main():
    frames=[source]
    frame=wall.copy()
    for i in range(1,120):
        frame=frame.copy()
        for bed in (left,right):
            frame[:,bed.x0:bed.x0+bed.X.shape[1]]=render(i,bed)
        frames.append(frame)
    artifact_io.save(frames,root)

if __name__=='__main__':
    main()
