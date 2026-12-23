#![workspace path]
"""Locked camera pour. All coordinates are in the source photograph."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
import artifact_io

ROOT=Path(__file__).resolve().parent
original=Image.open(ROOT/'first_frame.png').convert('RGB')
rgb=np.array(original)
src=rgb.astype(np.float32)
blur=np.array(original.filter(ImageFilter.GaussianBlur(2.25)),dtype=np.float32)
rng=np.random.default_rng(21871)
sin,cos,exp,sqrt=np.sin,np.cos,np.exp,np.sqrt

def grid(x1,y1,x2,y2):
    y,x=np.mgrid[y1:y2,x1:x2].astype(np.float32)
    return x,y

def sat(x):
    return np.clip(x,0.,1.)

def smooth(x):
    u=sat(x)
    return u*u*(3-2*u)

def ramp(a,b,x):
    return smooth((x-a)/(b-a))

def curve(x,data):
    return np.interp(x,*zip(*data)).astype(np.float32)

def mix(a,b,w):
    return a+(b-a)*w[...,None]

def pix(a):
    return np.clip(a+.5,0,255).astype(np.uint8)

def sample(a,x,y):
    ix=x.astype(np.int32)
    iy=y.astype(np.int32)
    dx=x-ix.astype(np.float32)
    dy=y-iy.astype(np.float32)
    if a.ndim==3:
        dx=dx[...,None]
        dy=dy[...,None]
    top=a[iy,ix]*(1-dx)+a[iy,ix+1]*dx
    bot=a[iy+1,ix]*(1-dx)+a[iy+1,ix+1]*dx
    return top+(bot-top)*dy

def randfield(h,w):
    return rng.standard_normal((h,w),dtype=np.float32)

def gauss(x):
    return exp(-x*x)

# Steady outflow through a fixed tap. Integrating dh/dt = -k sqrt(h)
# gives a quadratic decline in head. The second vessel is seen closer
# to the lens, and its shoulder tapers slightly near the top.
def levels(t):
    drop=4.94*t*(1-.0102*t)
    rise=drop*5.71+.00058*max(drop*5.71-106,0)**2
    return drop,rise

# Dispenser. Separate the near meniscus, seen through flutes, from
# the far edge, seen behind a stationary decorative relief.
dx,dy=grid(582,97,987,226)
jar=src[97:226,582:987]
rib=curve(dx,[(580,.078),(680,.104),(770,.122),(900,.152),(980,.174)])
front=[(580,146),(590,152),(600,157),(625,163),(645,167),(680,175),
       (705,179.5),(738,184.5),(772,188),(815,192),(860,193.5),
       (894,194),(920,192.5),(943,190),(962,186),(973,181),(980,175),(995,170)]
rear=[(585,151),(608,130),(635,113),(656,118),(680,120),(735,121),
      (755,121),(774,126),(811,131),(844,133),(862,135),(880,140),
      (900,144),(920,151),(947,158),(982,176)]
edge=curve(dx,front)
back=curve(dx,rear)
inside=ramp(589.1,591.2,dx+.078*(dy-155))*ramp(977.6,974.9,dx+.174*(dy-181))
# The tap and its washer obscure a portion of both the near and far lines.
under=curve(dx,[(580,160),(595,159),(602,161),(620,164),(646,167),(653,169)])
tap=ramp(-.3,1.6,dy-under)
tap*=ramp(0,1.9,649.2-dx)+ramp(-.7,1.6,dx-(685.1-.13*(dy-158)))
tap=np.where((dx>685.7-.09*(dy-152))|(dy<128),1,tap)
collar=sqrt(((dx-684.2)/48.4)**2+((dy-234.5)/44.65)**2)
tap*=ramp(.998,1.04,collar)
# Unobscured glass to the right of the handle
tap=np.where((dx>685.7-.09*(dy-152))&(dy<190),1,tap)
jar_mask=inside*tap
# Build a local texture of the meniscus beneath the lever. The waterline
# emerges from underneath it during the shot.
under_sample=690+(dx-589)*1.09
under_y=curve(under_sample,front)
red_detail=(jar-blur[97:226,582:987])[:,:,1]

def dispenser(frame,t,drop):
    delta=drop*(1+.035*sin((dx-580)*.009))+.21*sin(16*t+dx*.043)*min(t*3,1.)
    sx=dx+rib*delta
    sy=dy-delta
    rel=dy-edge
    # Move the demarcation along each glass rib. Ease its contribution
    # to zero both above the new interface and below the shading band.
    moved=sample(src,sx,sy)
    hidden=sample(src,under_sample,under_y+rel-delta)
    hidden+=np.clip(red_detail,-17,28)[...,None]*.78
    hidden*=np.array([.941,.947,.947],np.float32)
    moved=mix(hidden,moved,ramp(684,690,dx))
    line=ramp(-14,-2,rel)*ramp(9,2,rel-delta)*jar_mask
    line=np.where(dx<681,line*ramp(.05,2.8,delta),line)
    # The back of the liquid surface tints the glass. Remove that tint
    # progressively as the surface recedes. Leave glass highlights in place.
    by=dy-back
    amp=ramp(614,649,dx)*ramp(964,887,dx)
    shift=delta*.92
    # Use local red chroma to infer how much of each pixel is
    # transmitted light, without tinting the neutral speculars.
    chroma=np.clip(jar[:,:,0]-jar[:,:,1]+1,0,47)
    undulations=sin((dx+rib*(dy-140))*.52)+.46*sin(dx*.94)
    moving=by-shift-undulations*(.46+.88*ramp(765,914,dx))
    amp*=ramp(0,6,shift)*ramp(-8,-1,by)
    amp*=ramp(109,116,dy)*ramp(225,201,jar[:,:,1])
    amp*=np.where((dx<686)&(dy>143),ramp(148,143,dy),1)
    amp*=ramp(0,11,edge-dy)
    loss=ramp(4.2,-2.8,moving)*chroma
    shade=gauss((moving-2.4)/3.36)*ramp(0,26,chroma)
    clear=jar+(amp*loss)[...,None]*np.array([.91,1.90,1.89],np.float32)
    clear-=(amp*shade)[...,None]*np.array([19,28,27],np.float32)
    frame[97:226,582:987]=pix(mix(clear,moved,line))

# Glass outline in the image plane, including refraction at the shoulder.
def walls(y):
    left=curve(y,[(320,533),(341,531.2),(348,528.6),(357,523.7),(366,519),
                  (374,516.9),(388,514.6),(410,512.3),(450,509.9),
                  (490,507.3),(520,506.2),(560,504.9),(603,504)])
    right=curve(y,[(320,702),(341,703),(352,703),(365,706),(375,709.3),
                   (382,710.3),(391,709.9),(405,708.1),(421,708.5),
                   (443,708.1),(467,705.1),(484,703.6),(505,701.5),
                   (528,699.8),(546,697.1),(566,696.1),(607,691)])
    return left,right

# Shape of the elliptical surface as refracted by the glass.
rearline=[(-1,510),(-.992,504),(-.961,497),(-.90,490),(-.83,484),
          (-.72,478.7),(-.59,474.5),(-.46,470.5),(-.3,467.4),
          (-.14,466.3),(.07,466.8),(.24,468.5),(.41,472),(.58,477),
          (.72,482.5),(.84,490),(.925,499),(.98,510),(1,521)]
nearline=[(-1,510),(-.991,518),(-.954,524),(-.89,529),(-.79,534),
          (-.62,539),(-.48,543),(-.29,547.6),(-.12,550),(0.,552),
          (.22,554.6),(.42,554.7),(.56,552.8),(.71,548.5),(.83,544),
          (.95,536),(.986,530),(1,521)]

gx,gy=grid(495,293,721,604)
glass=src[293:604,495:721]
gl,gr=walls(gy)
width=gr-gl
v=(gx-gl)/width
wall=ramp(-.4,1.25,np.minimum(gr-gx,gx-gl))
# Body of the juice. Continue the vertical caustics from the full region
# of the glass, keeping reflections fixed relative to the walls.
sample_y=570+17*(1+sin((gy-570)*.051-1.57))
body=sample(src,505+np.clip(v,-.15,1.14)*188.5,sample_y)
body+=np.array([2.8,1.9,.75],np.float32)*sat((570-gy)/165)[...,None]
body+=randfield(*gy.shape)[...,None]*.83
body=mix(body,glass,ramp(562,588,gy))
# The two sharp window reflections and some weaker ones are on the
# front of the glass. They stay above the changing fluid layers.
high=gauss((gx-540)/14)*gauss((gy-377)/19)+gauss((gx-645)/10)*gauss((gy-396)/20)
shines=ramp(.066,.33,high)*ramp(126,231,glass[:,:,2])
broad=gauss((gx-690)/13)*gauss((gy-389)/29)*.19
broad+=gauss((gx-520)/5)*gauss((gy-369)/18)*.31
strip=gauss((gx-581)/26)*gauss((gy-417-.28*(gx-581))/3.4)
shine_detail=np.maximum(0,(glass-blur[293:604,495:721])[:,:,2]-8)
broad+=strip*(.059+shine_detail*.0036)
broad+=gauss((gx-680)/12)*gauss((gy-451)/10)*shine_detail*.0038
rimfront=curve(gx,[(526,324),(533,333),(540,339),(551,344),(575,350),
                   (605,355),(630,357.2),(650,357.9),(671,356),(688,351),(699,343),(705,335)])
rim=ramp(532,550,gx)*ramp(703,688,gx)*gauss((gy-rimfront)/3.15)
wall_glint=gauss((gx-gr+6)/1.7)*(.074+.048*sin(gy*.093))+gauss((gx-gl-4)/1.6)*.025

# Flow in the jet. Use the initial stream as its optical cross section.
# Fluctuations are sampled along the free-fall time of liquid elements.
def axis(y):
    return curve(y,[(285,631),(299,630.45),(308,628.2),(325,626.1),
               (346,624.0),(356,623.2),(365,621.15),(381,618.4),
               (403,616.3),(423,613.3),(442,610.9),(460,607.7),
               (480,605.4),(500,603.3),(530,600.4),(600,592)])

def radius(y):
    return curve(y,[(290,12.3),(302,12.3),(318,11.65),(334,10.8),
                  (351,10.3),(362,10),(378,8.4),(410,8.05),(447,7.75),(515,7.45)])

waves=randfield(1000,18)
def jet(t,drop):
    x,y=gx[0:242,89:160],gy[0:242,89:160]
    r=radius(y)
    z=np.maximum(y-298,0)
    # Time of flight for an accelerating liquid column
    flowtime=(sqrt(1550**2+2*26300*z)-1550)/26300
    f=t-flowtime
    p=ramp(298,312,y)
    dev=p*(.55*sin(f*33)+.36*sin(f*63+1.8)+.17*sin(f*99+2))*(.44+.004*z)
    dev+=p*.35*sin(t*12.3+.016*y)
    c=axis(y)+dev
    widthmod=p*(.023*sin(f*69)+.022*sin(37*f+1.3)-.0021*drop)
    u=(x-c)/(r*(1+widthmod))
    # Surface striations and small reflected highlights.
    m=ramp(1.3,.67,abs(u))*p
    y0=y+m*(2.1*sin(f*91+u*1.7)+1.9*sin(52*f+.7))
    y0=np.maximum(299,y0)
    x0=axis(y0)+u*radius(y0)+m*(.59*sin(f*91+u*3)+.38*sin(64*f-u*4))
    texture=sample(src,x0,y0)
    pat=sample(waves,8+np.clip(u,-1.7,1.7)*3.8,50+f*154)
    flare=gauss((u-.83+.067*sin(f*103))/.115)
    catch=gauss((u+.73+.14*sin(f*80))/.106)
    shine=(flare*(.58+.42*sin(110*f))**4+catch*(.5+.5*cos(87*f))**4)
    lum=(pat*5.1+3.3*sin(f*83+u*8)+shine*(17+34*gauss((y-335)/48)))*m
    texture+=lum[...,None]*np.array([1.,.88,.61],np.float32)
    return texture,u,p

# Foam and moving waves. Remove the photographed column from the top
# texture before compositing the animated jet over it.
foam=src.copy()
fx,fy=grid(578,451,631,531)
fa=axis(fy)
off=fx-fa
repair=ramp(11.7,6.3,abs(off))*ramp(527,500,fy)
tx=fa+np.where(off>0,13.,-13.)+.7*off
replacement=sample(src,tx,fy)
foam[451:531,578:631]=mix(foam[451:531,578:631],replacement,repair)
foamblur=np.asarray(Image.fromarray(pix(foam)).filter(ImageFilter.GaussianBlur(1.65)),dtype='f')
grain=randfield(266,540)
mist=randfield(164,460)
# Individual bubbles follow outward trajectories, with finite lifetimes.
N=430
phase=rng.random(N)
life=rng.uniform(.28,1.58,N)
theta=rng.uniform(0,2*np.pi,N)
ra=rng.uniform(.55,1.06,N)
sizes=np.minimum(4.8,.64+rng.exponential(.96,N))
brightness=rng.uniform(.36,1,N)
py,px=np.mgrid[-6:7,-7:8].astype('f')
def bubbles(t,cx,cy,rx,ry,X,Y,ix):
    age=(phase+t/life)%1
    ang=theta+.31*age+.043*sin(t*11+theta*6)
    dist=ra*(.31+.735*age**.78)
    bx=dist*cos(ang)
    by=dist*sin(ang)
    # Bubbles collect at the far side of the glass and by the walls.
    bx+=ix*(1-dist)
    bx+=.018*sin(7*t+theta*13+ra*27)
    by+=.032*sin(8*t+theta*23)
    x=cx+rx*bx
    y=cy+ry*by+.074*rx*bx+1.1*sin(11*t+theta*12)
    strength=brightness*ramp(0,.17,age)*ramp(1,.88,age)*ramp(1.025,.94,sqrt(bx**2+by**2))
    strength*=.35+.65*ramp(.35,-.38,by)
    rad=sizes*(.81+.32*age)
    row=np.rint(y).astype(int)-int(Y[0,0])
    col=np.rint(x).astype(int)-int(X[0,0])
    keep=(row>=6)&(row<Y.shape[0]-6)&(col>=7)&(col<X.shape[1]-7)&(strength>.02)
    def vec(q):
        return q[keep,None,None].astype('f')
    u=px+vec(np.rint(x)-x)
    v=(py+vec(np.rint(y)-y))*1.36
    R=vec(rad)
    d=sqrt(u*u+v*v)
    l=(14*gauss((d-R)/.81)-14*gauss(d/R))
    l+=55*gauss((u+R*.42)/.78)*gauss((v+R*.74)/.87)
    l+=21*gauss((u-R*.43)/.85)*gauss((v-R*.72)/1.)
    l*=vec(strength)*1.23
    # Rasterize the small specular patches additively
    inds=(row[keep,None,None]+py.astype(int))*X.shape[1]+col[keep,None,None]+px.astype(int)
    return np.bincount(inds.ravel(),l.ravel(),minlength=X.size).reshape(X.shape).astype('f')

def fill(frame,t,drop,rise):
    cy=510.1-rise
    cx=603.75+rise*.071
    rx=94.35-.003*rise-.051*max(0,rise-103)
    ry=43.85-.089*rise
    # A narrow working area surrounding the free surface.
    start=max(0,int(cy-293)-72)
    end=int(cy-293)+78
    s=np.s_[start:end,:]
    X,Y=gx[s],gy[s]
    u=(X-cx)/rx
    # Refraction through the curved shoulder compresses the far margins
    # of the surface as the glass becomes full.
    a=(gl[s]+2.8)
    b=(gr[s]-3.35)
    corr=ramp(421,344,Y)
    u+=corr*(2*(X-a)/(b-a)-1-u)*abs(u)**2
    z=(Y-cy-.076*(X-cx))/ry
    ix=(float(axis(np.float32(cy)))-cx)/rx
    d=sqrt((u-ix)**2+z*z)
    phi=np.arctan2(z,u-ix)
    # Long waves, a running capillary ripple and small irregular eddies
    w1=sin(5.3*t+2*u+.47)*1.06+sin(3.5*t+2.4*z)*.68
    w2=sin(17.4*d-28*t+.84*sin(4*phi+5.4*t))+.53*sin(28*d-39.1*t+3*phi)
    wave=w1+w2*(1.08-.57*sat(d))
    wave*=ramp(0,.23,t)
    # Coordinates on the initial surface. Separate down-view foreshortening
    # from the slope of the line in the camera plane.
    by=curve(u,rearline)
    near=curve(u,nearline)
    sy=510.1+3.6*u+(Y-cy-3.6*u-wave)*43.85/ry
    sx=603.75+94.35*u
    above=sy-by
    below=near-sy
    mid=ramp(-2,10,above)*ramp(-4,11,below)*ramp(1,.83,abs(u))
    factor=ramp(0,.28,t)
    curlx=3.35*sin(4.4*z+2.2*u+5.2*t)+2*cos(z*9-7*t+4*u)+1.62*sin(14*u-10.2*t+3*z)
    curly=1.66*cos(6*u+3.5*t)+sin(5*z-4*u-7*t)+.73*sin(11*z+7*u-10*t)
    small=sample(grain,190+u*17+30*t,90+z*7.6+6*t)
    ripple=sample(mist,145+u*10+18*t,59+z*5+8*t)
    nearjet=gauss(d/.37)
    sx+=factor*((.24+.76*mid)*curlx+mid*(.63+nearjet)*small)
    sy+=factor*((.24+.76*mid)*curly+mid*(.54+nearjet*.72)*ripple)
    sy=np.maximum(sy,by-3.4)
    light=sample(foam,sx,sy)
    # Dissipating fine foam, renewed from different areas of the bubble
    # texture with decorrelated movement in the two principal directions.
    fx=573+29*sin(1.98*u+.8+.49*t)+4*small+curlx*.62
    fx=np.where(fx>590,fx+28,fx).astype('f')
    fy=487+12*sin(2.95*z+1.15*t)+ripple*1.62
    fdetail=sample(foam,fx,fy)-sample(foamblur,fx,fy)
    q=gauss((z+.51)/.64)*ramp(.97,.68,abs(u))
    softness=sample(foamblur,sx,sy)
    dissolve=factor*mid*sat(.4+.24*sin(u*9+z*6+t*5)+.15*cos(u*5-4*t))
    light=mix(light,softness,dissolve)
    light+=fdetail*(factor*q*mid*.59)[...,None]
    # Tiny bubbles on the back of the pool refract the background
    # and gather against the wall. Their silhouettes break up the rim.
    cluster=ramp(13,1,above)*ramp(-4,2,above)*ramp(.93,.41,abs(u))
    detail=sample(foam,574+16*sin(7*u+.6*t)+u*6+small,482+above+2.2*ripple)
    low=sample(foamblur,574+16*sin(7*u+.6*t)+u*6+small,482+above+2.2*ripple)
    light+=((detail-low)*1.05+3.1)*(cluster*factor)[...,None]
    # Transient highlights on wave crests around the plunge point.
    crest=(np.maximum(0,.59*w2+.47*ripple+.45*small)**3)
    lum=(crest*7.2+2.6*small+2.2*ripple)*(.62+.93*nearjet)*mid
    lum-=12*gauss((d-.136)/.089)
    lum+=bubbles(t,cx,cy,rx,ry,X,Y,ix)
    light+=lum[...,None]*factor*np.array([.86,1.,.95],np.float32)
    # Cover the newly filled portion of the cylinder. The diffuse red
    # plume below the surface follows the incoming flow.
    result=glass.copy()
    depth=gy-cy
    body_now=body.copy()
    cloud=gauss((gx-cx-5*sin(.061*depth-7*t))/(10+.32*np.maximum(depth,0)))*gauss((depth-53)/58)
    fluct=sin(.097*gx+.115*depth-15*t)+.74*cos(.142*gx-.084*depth+10*t)
    body_now+=((3+2.25*fluct)*cloud*factor)[...,None]*np.array([1,.68,.29],np.float32)
    body_now+=gauss((depth-42)/29)[...,None]*np.array([1.,2.7,1.55],np.float32)
    body_now=mix(body_now,glass,ramp(571,598,gy))
    wet=ramp(50,58,depth)
    # Wetting at the side walls is a few pixels outside the apparent
    # limits of the upper (air-side) ellipse.
    side=np.maximum(abs(u)-.964,0)
    boundary=above-.55+1.36*ramp(.92,1.0,abs(u))
    boundary+=ramp(.91,1,abs(u))*(np.minimum(above,0)*(-.23))
    edgefoam=ramp(.78,.4,abs(u))*ramp(-.15,-.5,z)
    boundary+=edgefoam*(2.6+.87*small)
    wet[s]=ramp(-2.3,2.65,boundary-26*side)
    wet*=wall
    result=mix(result,body_now,wet)
    surface=ramp(-1.95,2.25,above+edgefoam*3.05)*ramp(-11,-2,below)*ramp(1.018,.982,abs(u))
    surface*=wall[s]
    result[s]=mix(result[s],light,surface)
    # Optical column is drawn last with its submerged end disappearing
    # below an irregular elliptic contact patch.
    j=np.s_[0:242,89:160]
    stream,ju,p=jet(t,drop)
    x,y=gx[j],gy[j]
    h=y-cy
    jag=1.92*sin(39*t+4*ju)+1.46*cos(47*t-5*ju)
    opacity=ramp(1.21,.71,abs(ju))*ramp(13+jag,-11+jag,h)
    dry=ramp(-24,-45,h)*ramp(1.59,1.08,abs(ju))
    opacity=np.maximum(opacity,dry)*ramp(298.4,302,y)
    # At contact, the jet picks up the darker colour of the pool.
    tint=ramp(-49,-2,h)
    colour=np.array([146,48,14],np.float32)
    stream=mix(stream,colour,.38*tint*ramp(1,.53,abs(ju)))
    result[j]=mix(result[j],stream,opacity)
    reflected=mix(result,np.array([213,210,225],np.float32),sat(broad+wall_glint)*wet)
    result=mix(reflected,glass,np.maximum(shines,rim*.93))
    # Let the photographed microstructure give way to the moving texture
    # over the first handful of frames.
    blend=sat(t*7.5)
    frame[293:604,495:721]=pix(glass+(result-glass)*blend)

def render(i):
    frame=rgb.copy()
    if i:
        t=i/24.
        drop,rise=levels(t)
        dispenser(frame,t,drop)
        fill(frame,t,drop,rise)
    return frame

class Frames:
    def __len__(self):
        return 120
    def __getitem__(self,i):
        if i>=120:
            raise IndexError
        return render(int(i))

def export_preview():
    """Stream an exact, browser-viewable animated PNG from the saved frames."""
    from io import BytesIO
    from struct import pack,unpack
    from zlib import crc32
    # RGB source replacement within the animated area avoids storing
    # duplicate pixels of the surrounding room in every frame.
    with (ROOT/'pour.png').open('wb') as out:
        def chunk(tag,data):
            out.write(pack('>I',len(data))+tag+data+pack('>I',crc32(tag+data)))
        out.write(b'\x89PNG\r\n\x1a\n')
        chunk(b'IHDR',pack('>IIBBBBB',1280,720,8,2,0,0,0))
        chunk(b'acTL',pack('>II',120,0))
        seq=0
        for i in range(120):
            x,y=(495,97) if i else (0,0)
            with Image.open(ROOT/'frames'/f'{i:02d}.png') as im:
                if i:
                    im=im.crop((x,y,987,604))
                chunk(b'fcTL',pack('>IIIIIHHBB',seq,*im.size,x,y,1,24,0,0))
                seq+=1
                buf=BytesIO()
                im.save(buf,format='PNG',compress_level=4)
            buf.seek(8)
            while True:
                n,kind=unpack('>I4s',buf.read(8))
                block=buf.read(n)
                buf.read(4)
                if kind==b'IEND':
                    break
                if kind==b'IDAT':
                    if i==0:
                        chunk(kind,block)
                    else:
                        chunk(b'fdAT',pack('>I',seq)+block)
                        seq+=1
        chunk(b'IEND',b'')

if __name__=='__main__':
    artifact_io.save(Frames(),ROOT)
    export_preview()
    print('Saved',flush=True)
