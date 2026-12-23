"""Procedural close-up on magnesium. All dimensions and textures are in image pixels."""
from pathlib import Path
import numpy as np
import cv2 as cv
from PIL import Image
import artifact_io
import math
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
root=Path(__file__).resolve().parent
W,H=1280,720
F=np.float32
pi=np.pi
sin,cos=np.sin,np.cos
rng=np.random.default_rng(62123)
def grid(w,h):
    return np.arange(w,dtype=F)[None,:],np.arange(h,dtype=F)[:,None]
X,Y=grid(W,H)
def sat(x):
    return np.clip(x,0.,1.)
def ramp(x,a=0.,b=1.):
    x=sat((x-a)/(b-a))
    return x*x*(3-2*x)
def ga(x):
    return np.exp(-x*x)
def color(*x):
    return np.asarray(x,dtype='f')
def rgb(x,c):
    return x[...,None]*color(*c)
def mix(a,b,m):
    if isinstance(m,np.ndarray) and m.ndim==2 and a.ndim==3:
        m=m[:,:,None]
    return a+(b-a)*m
def blur(im,s):
    return cv.GaussianBlur(im,(0,0),s) if s>0.15 else im
def noise(w,h,sx,sy=None):
    return cv.resize(rng.standard_normal((max(1,round(h/(sy or sx))),max(1,round(w/sx))),dtype=F),(w,h),interpolation=cv.INTER_CUBIC)
def sample(a,x,y):
    return cv.remap(a,*np.broadcast_arrays(x.astype(F,copy=False),y.astype(F,copy=False)),cv.INTER_LINEAR,borderMode=cv.BORDER_WRAP)
def gradient(t,p):
    return np.interp(t,*zip(*p)).astype(F)
def compose(canvas,layer):
    return canvas*(1-layer[:,:,3:])+layer[:,:,:3]
def rgba(c,m):
    return np.dstack((c*m[...,None],m))
def fieldblur(a,r):
    v=blur(a,.62)
    last=.62
    for s in [1.4,2.9,5.5,9]:
        if r.max()<=last: break
        v=mix(v,blur(a,s),ramp(r,last,s))
        last=s
    return v
# Out-of-focus reflections on a dark lab bench and glassware
def lab():
    x=X;y=Y
    d=noise(W,H,165)*2+noise(W,H,50)*.6
    b=color(7,10,14)+rgb(ga((x-350)/660)*ga((y-175)/370),(14,21,25))+rgb(d,(1,1,1))
    def disk(cx,cy,r,soft=6):
        return ramp(np.hypot(x-cx,y-cy),r+soft,r-soft)
    def rect(l,t,r,bt,edge=3):
        return (ramp(x,l-edge,l+edge)*ramp(x,r+edge,r-edge))*(ramp(y,t-edge,t+edge)*ramp(y,bt+edge,bt-edge))
    b+=rgb(ga((x-1140)/150)*ga((y-340)/450),(15,12,8))
    b+=rgb((.68+.34*cos(x*.021))*rect(-50,-50,220,490,24),(16,23,28))
    b+=rgb(rect(276,-10,306,565,8)+.55*rect(240,-20,257,500,8),(11,14,16))
    b+=rgb(rect(870,-50,955,460,12)*ga((y-218)/235),(7,13,17))
    b+=rgb(rect(992,-50,1023,520,4)+rect(1042,54,1060,522,7),(14,17,18))
    # glass lip and narrow streaks of light
    for cx,cy,rx,ry,lum in [(50,309,140,17,1.1),(1206,379,154,15,.72),(1020,474,104,12,.42)]:
        z=(x-cx-.021*(y-cy))/rx
        l=ga((np.sqrt(z*z+((y-cy)/ry)**2)-1)*3)
        g=ramp(y,cy-14,cy+10)*ramp(y,681,604)
        b+=rgb(lum*(.8*l+.5*g*(ga((z-.9)*17)+ga((z+.96)*27))),(49,57,63))
        b+=rgb(lum*g*(ga((z+.72)*12)+ga((z-.6)*10)*.55)*(.3+.7*ga((y-cy-50)/90)),(40,52,63))
    b+=rgb(ramp(y,523,570)*(1+.44*sin(y*.054)+.28*sin(x*.011)),(12,14,15))
    b+=rgb(ga((y-588-.019*x)/15)*(.7+.42*sin(x*.017)),(13,18,20))
    b+=rgb(ga((x-126)/90)*ga((y-626)/26)+ga((x-1108)/115)*ga((y-652)/38),(28,31,34))
    b=cv.resize(blur(cv.resize(b,(320,180),interpolation=cv.INTER_AREA),3.9),(W,H),interpolation=cv.INTER_CUBIC)
    for a in [(154,308,32,27,(.81,.91,1)),(102,295,27,17,(.81,.9,1)),(58,456,44,41,(1,.73,.41)),(134,467,37,19,(1,.78,.56)),(1189,101,55,28,(.58,.77,1)),(1123,375,33,26,(1,.76,.46)),(1168,371,33,15,(1,.82,.59)),(1048,540,32,14,(.48,.71,1)),(204,75,62,15,(.61,.76,.82)),(1198,566,48,32,(.68,.83,1)),(313,587,38,13,(1,.86,.72))]:
        cx,cy,r,br,c=a
        b+=rgb(disk(cx,cy,r,14)*br,c)
    b*= (.98-.36*((x-640)/740)**2-.27*((y-360)/480)**2)[:,:,None]
    return b
bg=lab()

# Brushed stainless steel jaws, drawn at twice final resolution
def jaw(top):
    w,h=960,760
    x,y=grid(w,h); x=x*.5+815; y=y*.5-2
    sign=1 if top else -1
    u=x-843 + (0 if top else 9)
    v=sign*(309-.255*(x-843)-y)
    a=sat((u-61)/400)
    lip=1.35+52*a**1.75
    z=v-lip
    ht=32+53*ramp(u,-63,390)+6*ramp(u,250,510)
    side=z/ht
    # Rounded tips, milled teeth
    speck=noise(w,h,2)
    n=noise(w,h,7,3)
    bevel=9+1.7*sin(u*.021)
    teeth=(.5+.5*cos(.76*(u-.24*v)))**1.7*ramp(u,104,89)
    dist=np.minimum(np.minimum(z-teeth*2.2,ht-z),u+sign*.24*v-1.3)
    dist=np.minimum(dist,(u+sign*.24*v-1.3+np.minimum(z,ht-z)-6)*.7)
    m=ramp(dist+.19*n,-.35,.45)
    # Longitudinal polishing marks
    tex=noise(w,h,92,1.7)*7+noise(w,h,20,2)*4+noise(w,h,4)*3+noise(w,h,1)*7
    grain=sample(tex,2*u,2*z+.004*u+3*side)
    scratch=np.zeros((h,w),F)
    for j in range(480):
        p=rng.integers(0,w); q=rng.integers(0,220); l=rng.exponential(31)
        cv.line(scratch,(p,q),(p+int(l),q+int(l*rng.normal(.0,.22))),float(rng.uniform(-52,71)),1)
    grain+=sample(scratch,2*u,2*z)
    grain+=.85*n+speck*4
    uneven=noise(w,h,150,85)*.024+noise(w,h,47,16)*.004
    t=side+uneven
    # Bands of reflected surroundings and edge highlights
    if top:
        l=gradient(t,[(-.1,99),(.0,176),(.04,191),(.095,87),(.12,57),(.32,85),(.67,106),(.78,148),(.81,75),(.95,41),(1,160)])
        l+=30*sin(u*.022+.6)+23*cos(u*.045+.92)+10*noise(w,h,170,200)
        l+=54*ga((u+19)/78)
    else:
        l=gradient(t,[(-.1,50),(.0,43),(.04,81),(.08,112),(.105,180),(.125,47),(.44,31),(.58,46),(.74,75),(.88,120),(1,52)])
        l+=17*cos(u*.035-.85)+14*noise(w,h,115,160)
    l+=grain*(.54+.004*l)
    l=mix(l,27+22*teeth+grain*.4+49*ga((z-3.5)/1.3),ramp(z,8,4.8)*ramp(u,113,91))
    # fluted grip
    cut=(u+.03*u-sign*.28*v-238)/16.8
    flutes=ramp(cut,-.12,.02)*ramp(z,8,16)*ramp(ht-z,13,22)
    l+=flutes*(-56*ga(((cut+.5)%1-.5)/.22)+64*ga(((cut+.19)%1-.5)/.14))
    rim=ht-z
    edge=ramp(rim,bevel+1.4,bevel-.6)
    if top:
        edgeL=188+54*cos(u*.021-1.5)+8*n-87*ga((rim-1)/1.4)+13*grain/10
    else:
        edgeL=82+44*cos(u*.021-2)+grain+96*ga((rim-2)/1.7)
    l=mix(l,edgeL,edge)
    end=u+sign*.24*v
    l=mix(l,(138 if top else 60)+103*ga((end-5)/3)+grain,ramp(end,12,3))
    l+=73*ga((rim-bevel-1.9)/1.1)-54*ga((rim-bevel-4)/1.25)
    l=np.maximum(22,l)
    base=rgb(l,(.94,.98,1.016))+rgb(ga((u-194)/59)*t,(13,4,-8))
    reflection=(.37+1.4*ga((end-9)/8)+.55*ga((rim-5)/5)+.28*sin(u*.063)+.3*ga((z-6)/2))*(1-.6*a)+.0018*l
    return cv.resize(rgba(base,m),(w//2,h//2),interpolation=cv.INTER_AREA),cv.resize(reflection*m,(w//2,h//2),interpolation=cv.INTER_AREA)
jtop,jref=jaw(True)
jbot,bref=jaw(False)
jx,jy=grid(480,380)
jblur=.67+6.9*sat((jx-60)/420)**1.8
jtop=fieldblur(jtop,jblur)
jbot=fieldblur(jbot,jblur+.38)
jref=fieldblur(jref,jblur)
bref=fieldblur(bref,jblur+.38)

# The broad, scuffed face of the strip narrows where it twists in the grip.
def strip_y(x):
    d=x-464.
    return 455-.366*d-32*sin(d*.016)-7*sin(d*.038)-.096*np.maximum(d-302,0)+1.55*sin(d*.078)+.67*sin(d*.158)
def strip_w(x):
    d=x-464.
    return (19.5+2.9*sin(.035*d+.4)+3*sin(.012*d-.3)-6*ga((d-176)/24))*(1-.84*ramp(d,320,389))
def ribbon():
    w,h=990,530
    x,y=grid(w,h); x=x*.5+419; y=y*.5+245
    s=x-464
    n=noise(w,h,3); small=noise(w,h,1)
    t=(y-strip_y(x))/strip_w(x)
    edge=.58*noise(w,h,16,37)+.29*n+.16*small
    cut=s-11*t-1.4*sin(t*6)+edge
    high=strip_y(x)-strip_w(x)-y+edge
    low=y-strip_y(x)-strip_w(x)+edge*.68
    side=low-2.85-.95*cos(s*.059)
    mask=sat(.5-np.maximum.reduce([high,side,-cut,x-884+0*y]))
    # Grazing reflections across the kinks
    p=s-t*(6.4+.037*s)+noise(w,h,124,55)*2.6+noise(w,h,31,37)*.51
    l=gradient(p,[(-20,192),(3,211),(21,172),(46,111),(60,70),(66,90),(73,177),(95,202),(119,147),(135,113),(155,94),(161,188),(168,208),(177,122),(206,77),(248,118),(257,193),(266,210),(291,145),(314,108),(340,190),(359,80),(397,146)])
    l+=20*t*cos(p*.04)+16*sin(2*t+p*.026)+9*sin(p*.32+2*t)+12*noise(w,h,44,130)
    brushed=noise(w,h,2)*16+noise(w,h,12,1.6)*14+noise(w,h,52,2.5)*11+noise(w,h,31,12)*8
    scores=np.zeros((h,w),F)
    for i in range(1350):
        xx,yy=rng.integers(0,w),rng.integers(30,200)
        length=int(rng.exponential(26))
        cv.line(scores,(xx,yy),(xx+length,yy+int(length*rng.normal(0,.14))),float(rng.uniform(-85,96)),int(rng.choice([1,1,2])))
    l+=.8*sample(brushed+scores,2*s,104+t*44+.006*s+.5*n)
    l+=6*small+6*n+7*noise(w,h,7)
    l+=68*ga((high+1.25)/1.2)-46*ga((high+3.4)/1.5)+91*ga((low+1)/1.6)
    l=mix(l,46+24*cos(s*.054)+11*n+52*ga((side+.6)/.83),ramp(low,-.18,.6))
    l+=57*ga((cut-1.4)/1.05)
    l*=1-.65*ramp(s,362,387)
    base=rgb(np.maximum(l,10),(.962,.978,1.))
    shine=(.24+.004*l+.48*cos(p*.057-2)+1.22*ga((p-51)/11)+1.56*ga((p-147)/17)+1.7*ga((p-228)/18)+.75*ga((low+2)/4.2))
    return blur(cv.resize(rgba(base,mask),(495,265),interpolation=cv.INTER_AREA),.54),blur(cv.resize(shine*mask,(495,265),interpolation=cv.INTER_AREA),.6)
foil,fref=ribbon()

# Time coherent texture coordinates for the rising plume
banks=[blur(rng.standard_normal((512,512),dtype=F),1.55)*5.6 for i in range(6)]
def tex(i,u,v,f=1.):
    return sample(banks[i%6],u*(1.5/f),v*(1.5/f))
def comb(i,x,scale=1):
    return float(np.interp(x/scale,np.arange(len(lines[i])),lines[i]))
lines=rng.normal(size=(9,220))
def flame(t,xx,yy):
    # yy is height above the ignition point.
    beat=.92+.125*comb(0,t,2.5)+.064*comb(1,t)+.16*ga((t-22)/3)
    h=1+(.12*comb(3,t,2.3)+.053*comb(4,t)+.09*sin(.53*t))
    y=yy/(1.02*h)*ramp(yy,-35,22)+1.43*yy*ramp(yy,22,-35)
    drift=ramp(y,-30,170)
    u=xx+.12*y-drift*(14*sin(y*.043-t*.46)+13*sin(y*.024-t*.28+1))
    v=y-t*22.
    k=tex(0,u+3*t,v,33)
    j=tex(1,u,v-5*t,44)
    u=u+(4+13*drift)*k
    y=y+(5+15*drift)*j
    a=tex(2,u,y-26*t,17)
    b=tex(3,u+4*t,y-24*t,13)
    u=u+(3.8+7*drift)*a
    y=y+(4.2+10*drift)*b
    n=tex(4,u,y-29*t,6)
    m=tex(5,u-2*t,y-31*t,5)
    u+=n*(1.75+2.2*drift)
    y+=m*(1.7+2*drift)
    z=tex(0,u+1.3*t,y-35*t,2.7)
    d0=np.hypot(u*.90,(y-9)*.94)
    d1=np.hypot((u+5)*1.19,(y-40)*.55)
    field=np.minimum(d0-38,d1-42)+z*1.8
    fire=1.9*ramp(field,29,-11)+.58*ramp(field,8,-20)
    fire+=.64*ga((d1/60))+.42*ga(d0/53)
    # Wisps break off the upper edge
    fire+=.36*ga((u+3)/32)*ga((y-94)/48)*(.76+.32*j)
    fire+=.32*ga(xx/32)*ga(yy/36)
    # Let all contributions vanish continuously before the border of the patch
    fire*=ramp(yy,-117,-65)*ramp(yy,291,206)*ramp(abs(xx),179,139)
    return np.maximum(fire,0),np.clip(beat,.67,1.25)

sx,sy=grid(496,270)
def vapour(t,cx,cy):
    # Two translucent layers, parcel-like curls made from nested pixel displacements
    y=cy-2*sy
    x=2*sx-cx
    cloud=np.zeros((270,496),F)
    for layer in [0,1]:
        h=y+0*x
        lag=t-17
        q=x+(.38+.23*layer)*y+.00035*y*y-(16+21*layer)*sin(.021*y-.22*t-1.5*layer)
        u=q
        f=84-13*layer
        k=layer*3
        for j in range(5):
            d=10.8+1.35*layer+.93*j
            q1=tex(k+j,u+1.85*t,h-d*t,f)
            q2=tex(k+j+1,u-1.3*t,h-(d+.7)*t+711,f)
            amp=(.45 if j<2 else .31)*f*ramp(y,-125,185)
            u=u+amp*q1
            h=h+amp*q2
            f*=.52
        v=h-(11.7+1.75*layer)*t
        n=tex(k+2,u,v,44)+.48*tex(k+3,u,v,22)+.19*tex(k+4,u,v,9)
        w=38+np.maximum(0,y)*(.31+.12*layer)
        radius=(u+13*n)/w
        mask=ga(.83*radius)*ramp(h,lag*(12.8+1.1*layer)+52,lag*(12.8+1.1*layer)-86)
        dens=.13+.64*ramp(n,-.94,1.47)+.30*ga((n-.43)*2.84)+.21*ga((n+.22)*5.8)
        cloud+=mask*dens*(1-.32*layer)*ramp(y,-18,92)
    cloud=blur(cloud,.66)
    cloud*=ramp(t,16,23)*(153*ga(y/158)+76*ga(y/392))
    return cv.resize(cloud,(992,540),interpolation=cv.INTER_CUBIC)

# Small blue gas flame and rim entering from below
def igniter(a,t,light):
    if t>32:return
    back=ramp(t,19,33)
    cx=325-255*back+2*sin(.43*t)
    cy=674+300*back+1.4*sin(.32*t)
    bx=.532+.026*sin(.18*t)-.10*back; by=np.sqrt(1-bx*bx)
    x=X[:,:664]-cx; y=cy-Y[182:]
    z=bx*x+by*y; u=by*x-bx*y
    dest=a[182:,:664]
    r=54
    # cylindrical rim
    q=u/r
    e=np.sqrt(sat(1-q*q))
    n=tex(3,u,z,2.2)
    h=z+12*e+.32*n
    profile=gradient(q,[(-1.,108),(-.95,45),(-.86,78),(-.62,99),(-.55,130),(-.44,185),(-.4,143),(-.32,76),(-.28,48),(.12,27),(.49,43),(.79,107),(.94,65),(1,92)])
    l=profile*(1-.38*ramp(h,-62,-21))+n*7+6*tex(2,u*.18,z,1.1)
    l+=-17*ga((h+33)/1.1)+18*ga((h+30)/1.2)+35*ga((h+12)/2)
    c=rgb(l,(1.,.954,.894))
    c+=rgb(ga((h+11)/34)*(.28+.46*e),(4,21,62))
    hole=np.hypot(u/54,z/12)
    c=mix(c,color(88,100,126)+rgb(ga((u-15)/14),(80,91,98)),ramp(h,0,2))
    c=mix(c,color(9,15,28),ramp(hole,.86,.64))
    steel=ramp(abs(q),1.01,.986)*ramp(z-12*e,.6,-.55)
    c+=rgb((.12+ga((u-28)/11)+.43*ga((u+39)/5))*light,(65,72,90))
    dest[:]=compose(dest,blur(rgba(c,steel),1.85))
    # pale cyan inner cone and turbulent violet outer envelope
    p=z-37*t
    wob=tex(0,u,p,40)
    b=tex(1,u+21,p*1.19,17)
    fine=tex(5,u,p,6)
    j=ramp(z,0,370)
    v=u+j*(7*wob+2*b+1.2*fine+8*sin(t*.55-.024*z))
    dz=z+(14*wob+7*b+4*fine)*j
    rad=38*(1-ramp(dz,-74,281)**1.46)+1*b
    fade=ramp(z,-8,7)*ramp(dz,270,230)
    shell=ga((np.abs(v)-rad)/(3.6+3*j))
    cone=fade*(1.05*shell+.48*ramp(abs(v),rad+3,rad-4))
    plume=ramp(z,-10,32)*ramp(dz,492,187)
    size=43+22*sin(.008*dz)
    outer=plume*(.72*ga(v/size)+.59*ga((abs(v)-size*.72)/19)+.13*ga(v/91))
    outer*=.92+.076*wob+.05*b+.018*fine
    outer*=1-.71*ramp(rad-abs(v),0,17)*fade
    envelope=ramp(x+cx,664,593)*ramp(cy-y,182,252)
    dest+=rgb(blur(cone,1.9),(19,131,159))+rgb(outer*envelope,(38,73,195))
    dest+=rgb(envelope*ga(v/101)*ga((z-188)/224),(7,12,35))

# Residue and falling flecks
ax,ay=grid(350,400)
ax+=400;ay+=320
aw=noise(350,400,18)*3.7+noise(350,400,6)*2.6+noise(350,400,2)*1.4+noise(350,400,1)*.72
ar=noise(350,400,31)*3.2+noise(350,400,9)*2.1+noise(350,400,3)*1.4
ac=noise(350,400,13)*17+noise(350,400,4)*18+noise(350,400,1.3)*15
def residue(a,t,cx,light):
    if cx<472:return
    fall=max(0,t-88)
    for part in range(1+(fall>0 and fall<16)):
        # A piece breaks away and falls
        x=ax+float(part)*(fall*1.7+.21*fall**2)
        y=ay-float(part)*(1.93*fall**2+.014*fall**2*(511-x))
        d=cx-x
        offset= .46*d+(.40*d)*ramp(x,560,468)+9*sin(.086*x+.6)+4*sin(.148*x)+1.6*cos(.285*x)
        bend=ramp(d,0,100)
        yy=y-bend*offset
        q=sample(aw,ax-400,yy-320)
        p=sample(ar,ax-400,yy-320)
        z=yy-strip_y(x)-6
        width=13+4.1*sin(.16*x)+1.2*cos(.36*x)+3*cos(.083*x)
        e=(z+p)
        bound=width+q-abs(e)
        l=93-30*np.tanh(e/5)+sample(ac,ax-400,yy-320)+p*4
        l+=50*ga((e+width-3)/3)+10*ga((e-7)/4)
        l+=63*ga((d-54)/54)*light
        c=rgb(np.maximum(14,l),(.967,.986,1.))
        c+=rgb(ga((d-30)/28),(111,50,9))
        m=ramp(bound,-1.1,1.1)*ramp(x+q,461,466)*ramp(x-q,cx+3,cx-7)
        if fall>0:
            edge=ramp(x+p*1.8+q,529,533)
            m*=1-edge if part else edge
        a[320:,400:750]=compose(a[320:,400:750],blur(rgba(c,m),.76 if not part else 1+.17*fall))

def front(t):
    g=max(0,t-18)
    x=464+2.43*g+.068*g*sin(g*.134)+1.52*sin(.32*g)
    return x,float(strip_y(x))
specks=[]
for i in range(69):
    start=rng.uniform(18,123) if i>9 else rng.uniform(18.6,23.5)
    x0,y0=front(start)
    th=rng.uniform(0,2*pi)
    speed=rng.uniform(4.5,25)
    specks.append((start,x0+13*cos(th),y0+11*sin(th),speed*cos(th),speed*sin(th),rng.uniform(4,15),rng.uniform(.55,1.67),rng.uniform(.57,1.53)))
def sparks(a,t):
    if t<18:return
    c=np.zeros((675,880),F)
    for start,x,y,u,v,life,w,power in specks:
        dt=t-start
        if 0<dt<life:
            lum=power*ramp(dt,life,.31*life)
            def pos(d):
                return (x-64+u*d,y-45+v*d+.84*d*d)
            x1,y1=pos(dt-.69)
            x2,y2=pos(dt)
            l=max(0,int(min(x1,x2)-9));r=min(880,int(max(x1,x2)+10))
            top=max(0,int(min(y1,y2)-9));b=min(675,int(max(y1,y2)+10))
            if l>=r or top>=b:continue
            dx=X[:,l:r]-x1; dy=Y[top:b]-y1
            u=x2-x1;v=y2-y1
            k=sat((dx*u+dy*v)/(u*u+v*v+.0001))
            dist=((dx-u*k)**2+(dy-v*k)**2)/w**2
            c[top:b,l:r]+=lum*(.42+.65*k)*(np.exp(-dist)+.075*np.exp(-dist*.081))
    a[45:,64:944]+=rgb(c,(440,355,249))

# glare around the overexposed point and streaks from the aperture
lx,ly=grid(1296,1112); lx-=648;ly-=556
lr=np.sqrt(lx*lx+ly*ly)
azimuth=np.arctan2(ly,lx)
aura=ga(lr/375)*9+ga(lr/223)*18+ga(lr/132)*35+ga(lr/90)*83
for j in range(4):
    theta=.184+j*pi/4
    transverse=lx*sin(theta)+ly*cos(theta)
    axial=lx*cos(theta)+ly*sin(theta)
    aura+=ga(transverse/(1.7+abs(axial)*.012))*ga(axial/227)*(15+6*cos(j*pi))
    aura+=ga(transverse/(6+abs(axial)*.06))*ga(axial/183)*11
beam=noise(1024,1,3)+.6*noise(1024,1,13)
aura+=sample(beam,azimuth*(1024/(2*pi)),lr*0)*ga(lr/156)*5
aura=blur(aura,1.8)*ramp(lr,550,450)

def scene(t):
    cx,cy=front(t)
    burn=ramp(t,16.75,22.)
    hot=ramp(t,1,18)*(1-ramp(t,17,27))
    jet=1-ramp(t,19,31)
    # Brief exposure response to ignition
    exposure=1-.37*ramp(t,20,28)+.073*ramp(t,35,76)
    if burn>0:
        fire,strength=flame(t,(X[:,:370]-183),(303-Y[:460]))
        power=burn*strength
    else: power=0
    a=bg*exposure
    if t>16:
        fog=vapour(t,cx,cy)
        a[:540,:992]+=rgb(fog*(.73+.27*power),(.843,.898,1.))
    igniter(a,t,power)
    # Flame-lit steel
    jawlight=power*(.32+.49*ramp(cx,464,740))
    jj=a[:378,815:]
    jj[:]=compose(jj,jbot[2:,:465])
    jj[:]+=rgb(bref[2:,:465]*jawlight,(124,126,139))
    residue(a,t,cx,power)
    rr=a[245:510,419:914]
    x=X[:,419:914]
    y=Y[245:510]
    dx=x-cx; dy=y-cy
    dist=np.hypot(dx,dy*.81)
    m=ramp(dx+.14*dy,-6,5) if burn>.5 else 1.
    metal=foil[:,:,:3]*(.36+.64*exposure)
    metal+=rgb(fref*jet*ga(dist/159),(2,19,68))
    metal+=rgb(fref*power*(.23+.72*ga(dist/88)+.31*ga(dist/197)),(77,80,91))
    heat=hot*ga(dist/36)+power*ga(dist/49)
    metal=mix(metal,rgb(foil[:,:,3],(184,51,7)),sat(heat*1.44))
    metal+=rgb(foil[:,:,3]*heat**2,(288,148,49))
    if isinstance(m,np.ndarray):metal*=m[:,:,None]
    rr[:]=rr*(1-foil[:,:,3:]*np.asarray(m)[...,None])+metal
    jj[:]=compose(jj,jtop[2:,:465])
    jj[:]+=rgb(jref[2:,:465]*jawlight,(117,120,130))
    if hot>0:
        heat_dist=np.hypot(X[:,189:753]-cx,(Y[170:]-cy)*.89)
        h=ga(heat_dist/24)*136+ga(heat_dist/51)*72+ga(heat_dist/103)*12
        a[170:,189:753]+=rgb(h*hot**2,(1,.42,.058))
        # glow on the hot edge
        rr[:]+=rgb(hot**3*ga((dx-3)/9)*ga(dy/18),(145,95,19))
    if burn>0:
        ix=int(round(cx)); iy=int(round(cy))
        # Broad veiling glare
        l=max(0,ix-648);r=min(W,ix+648)
        a[:,l:r]+=rgb(aura[556-iy:556-iy+H,648+l-ix:648+r-ix]*power,(.79,.899,1.14))
        # Light from the flame, scattered over several scales
        flick=blur(fire,1.5)
        middle=blur(fire,5.2)
        wide=cv.resize(blur(cv.resize(fire,(93,115),interpolation=cv.INTER_AREA),4.7),(370,460),interpolation=cv.INTER_CUBIC)
        patch=a[iy-303:iy+157,ix-183:ix+187]
        patch+=rgb(wide*power,(42,54,82))
        patch+=rgb(middle*power,(71,85,126))
        patch+=rgb(flick*power,(348,322,288))
        patch+=rgb(flick*burn*(1-burn),(215,73,0))
        sparks(a,t)
        # faint reflections inside the lens
        gx=640+(640-cx)*1.47; gy=360+(360-cy)*1.47
        g=np.hypot(X-gx,Y-gy)
        a+=rgb(power*(ramp(g,68,48)*3+ga((g-52)/12)*2.1),(.48,1,.75))
    return a
# Smooth sensor shoulder and slight handheld drift
def photo(t):
    a=scene(t)
    over=np.maximum(a-220,0)
    a=np.minimum(a,220)+35*over/(over+35)
    a=blur(a,.5)
    dx=2.2*sin(t*.083)+.61*sin(t*.34)+.18*comb(7,t,1.9)
    dy=1.37*sin(t*.103+.73)+.49*sin(t*.39)+.18*comb(6,t,2.2)
    a=cv.warpAffine(a,np.array([[1.,0.,dx],[0.,1.,dy]],F),(W,H),flags=cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE)
    gen=np.random.default_rng(92003+t)
    grain=gen.standard_normal((H,W),dtype=F)
    a+=grain[:,:,None]*(1.07+.006*np.minimum(a,215))
    a+=gen.standard_normal((H,W,3),dtype=F)*.53
    return np.clip(a+.5,0,255).astype(np.uint8)
if __name__=='__main__':
    import time
    start=time.time()
    frames=[]
    for t in range(120):
        frames.append(photo(t))
        if t%20==0: print('Frame',t,'elapsed',round(time.time()-start,1),flush=True)
    artifact_io.save(frames,root)
    print('Saved',round(time.time()-start,1),flush=True)
