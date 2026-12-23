"""Render the actuator experiment in the coordinate system of the source photo."""
from pathlib import Path
import math
import numpy as np
from PIL import Image
import cv2
import artifact_io

cv2.setNumThreads(1)
root = Path(__file__).resolve().parent
original = Image.open(root/'first_frame.png').convert('RGB')
photo = np.asarray(original)
resize = Image.Resampling.LANCZOS
first = np.array(original.resize((1280,720),resize))
# Coordinates refer to pixel centres in the full size photograph.
X,Y = 1007.45,820.91
W,H = 212.23,682.47
k = 1.51e-5     # slight convergence of the verticals
cx = 886.
axis = 410.72
shoe = 33.
s0 = Y-axis
start = X-W-shoe
base = 714.6

def clip(t):
    return np.clip(t,0.,1.)

def ease(t):
    a=clip(t)
    return a*a*(3.-2.*a)

def gauss(t):
    return np.exp(-.5*t*t)

def blend(dst,src,a):
    dst[:] = np.clip(dst+(src-dst)*a[...,None]+.5,0,255).astype(np.uint8)

def grid(x1,y1,x2,y2):
    return np.arange(x1,x2,dtype='f')[None,:], np.arange(y1,y2,dtype='f')[:,None]

def sample(img,x,y,mode=cv2.INTER_LINEAR):
    return cv2.remap(img,x.astype('f'),y.astype('f'),mode,borderMode=cv2.BORDER_REPLICATE).astype('f')

def project(x,y):
    return cx+(x-cx)*(1+k*(Y-y))

def unproject(x,y):
    return cx+(x-cx)/(1+k*(Y-y))

def plate():
    """Replace only the initially hidden wall and stone. Keep the grain stationary."""
    bg=photo.copy()
    # Use nearby unobstructed wall with a local colour correction at both seams.
    x,y=grid(680,103,1050,718)
    fill=photo[103:718,1060:1430].astype('f')
    left=photo[103:718,741:776].mean(1)
    # Nozzle occludes the left reference over a short range
    left[288:328]=np.linspace(left[287],left[328],40)
    dl=left-fill[:,61:96].mean(1)
    dr=photo[103:718,1015:1046].mean(1)-fill[:,335:366].mean(1)
    a=ease((x-750)/270)[...,None]
    smooth=lambda p:cv2.GaussianBlur(p[:,None].astype('f'),(1,45),9)
    fill+=smooth(dl)*(1-a)+smooth(dr)*a
    m=ease((y-108)/25)*ease((1045-x)/32)*np.maximum(
        ease((x-739)/36),ease((x-680)/15)*ease((y-363)/24)*ease((456-y)/24))
    blend(bg[103:718,680:1050],fill,m)
    # The horizontal wall / stone boundary has a gentle defocus.
    x,y=grid(755,693,1055,842)
    tile=photo[693:842,1315:1615].astype('f')
    tile[:32]=.65*photo[694:726,1315:1615]+.35*tile[:32]
    tile+=np.array([4.,4.,4.],np.float32)
    # Extend the shadow of the fixed motor, fading beyond the end of its rail.
    table_dark=gauss((y-809)/15.5)*(18.5*ease((921-x)/178))
    tile-=table_dark[...,None]
    m=ease((x-755)/36)*ease((1054-x)/40)*ease((y-694)/17)*ease((841-y)/16)
    # Restore the underlying stone albedo in the initial reflected footprint.
    x,y=grid(709,825,1300,932)
    d=y-Y
    feather=2.8+.32*d
    ref=ease(.5+(x-795)/feather)*ease(.5+(1008-x)/feather)
    strength=(.73+.27*np.exp(-d/25))*ease((935-y)/34)
    rgb=bg[825:932,709:1300].astype('f')
    rgb+=(ref*strength)[...,None]*np.array([23,16,10],np.float32)
    bg[825:932,709:1300]=np.uint8(np.clip(rgb+.5,0,255))
    blend(bg[693:842,755:1055],tile,m)
    # Remove the small penumbra to the right of the original block.
    x,y=grid(1010,759,1310,851)
    delta=gauss((y-808)/18)*(9*ease((1290-x)/252))*ease((x-1010)/34)
    bg[759:851,1010:1310]=np.uint8(bg[759:851,1010:1310]+delta[...,None]+.5)
    return bg

clean=plate()
# A rectified textured front surface, excluding the original bevel and rim shadows.
u,v=grid(0,0,214,684)
tx=np.clip(project(X-W+u,Y-H+v),798,1005)+0*v
ty=np.clip(Y-H+v,142,816)+0*u
face=sample(photo,tx,ty,cv2.INTER_CUBIC)
# Neutralise the small amount of original local occlusion under the pressure pad.
face+=((1-ease((u-3)/21))*ease((v-190)/32)*ease((354-v)/27)*4.5)[...,None]
face=face.clip(0,255).astype('uint8')

def table(img,c,s,xram):
    x,y=grid(612,722,1930,932)
    dx=x-X
    d=y-Y
    # Long and short edges project into opposite halves of the table.
    # Broad, diffuse shadows from the two edges and the extending shaft.
    l,r=-W*c,H*s
    soft=23
    shadow=np.zeros((210,1318),'f')
    for lo,hi,slope in [(l,0,-s/max(.0001,c)),(0,r,c/max(.0001,s))]:
        h=np.clip(dx,lo,hi)*slope
        pen=13+.18*h
        spread=soft+.14*h
        band=ease(.5+(dx-lo)/(2*spread))*ease(.5+(hi-dx)/(2*spread))
        shadow+=band*gauss((d+12+.02*h)/pen)*(13.8/(1+h*.005))
    shadow+=ease((x-730)/198)*ease((xram+132-x)/235)*gauss((d+15)/17)*6.
    shadow*=ease((x-612)/115)*ease((y-722)/45)*ease((929-y)/42)
    # Contact occlusion in the wedge between the stone and the underside.
    xx=np.clip(dx,l,r)
    height=np.where(xx<0,-xx*s/max(.0001,c),xx*c/max(.0001,s))
    gap=np.hypot(dx-xx,height)
    shadow+=16*np.exp(-gap/18)*gauss((d+5)/7)
    shadow+=55*np.exp(-gap/3.4)*gauss((d-.24)/1.02)
    shadow+=18*np.exp(-gap/10)*gauss((d+1.7)/2.45)
    # Project the mirror image onto the mildly polished top. The reflection
    # gets increasingly diffuse and weak with distance from the stone.
    dep=np.maximum(0,d)
    left=np.maximum(-dep*c/max(s,.0001),l+(dep-s*W)*s/max(c,.0001))
    right=np.minimum(dep*s/max(c,.0001),r+(c*H-dep)*c/max(s,.0001))
    width=3.3+.49*dep
    reflection=ease(.5+(dx-left)/width)*ease(.5+(right-dx)/width)
    reflection*=ease((d+3)/6)*ease((933-y)/33)*(.73+.27*np.exp(-dep/25))
    a=img[722:932,612:1930].astype('f')
    a-=shadow[...,None]*np.array([1.04,1.,.91],'f')
    a-=reflection[...,None]*np.array([23,16,10],'f')
    img[722:932,612:1930]=np.uint8(np.clip(a+.5,0,255))

def block(img,c,s,contact):
    left=int(X-W*c)-8
    top=int(Y-H*c-W*s)-7
    right=int(X+H*s)+15
    x,y=grid(left,top,right,825)
    x=unproject(x,y)
    dx=x-X
    dy=Y-y
    u=W+c*dx-s*dy
    level=s*dx+c*dy
    v=H-level
    # Millimetre-scale edge rounding in screen space. Retain directional
    # highlights on whichever edge is turned towards the overhead softbox.
    ex=np.minimum(u,W-u)
    ey=np.minimum(level,v)
    dist=np.minimum(ex,ey)
    corner=(ex<4)&(ey<4)
    dist[corner]=4-np.hypot(4-ex[corner],4-ey[corner])
    a=ease(.5+dist/1.62)
    col=sample(face,u,v,cv2.INTER_CUBIC)
    bright=(dy-level)*.013 + (W-u)*s*.006 - np.maximum(dx,0)*.0075
    bright-=3.5*s*s
    bright-=4.5*np.exp(-np.maximum(0,dy)/13.)
    occluded=ease((83.-np.abs(level-contact))/17.)*ease((10.-u)/8.)
    bright-=9*np.exp(-np.maximum(0,u)/12.)*ease((92.-np.abs(level-contact))/35.)
    # Thin rounded edges catch the overhead strip. The edge looking down
    # receives only the darker bounce from the bench.
    ny=np.where(ex<ey,np.where(u<W/2,s,-s),np.where(v<H/2,c,-c))
    bright+=(86*np.maximum(0,ny)**2*(1-occluded)-17*np.maximum(0,-ny)-4-31*occluded)*gauss((dist-.27)/.64)
    bright-=4.2*gauss((dist-1.86)/.77)
    col+=bright[...,None]
    blend(img[top:825,left:right],col,a)

# The original metal cross-sections retain the light box reflections.
piston=photo[393:430,734:776].copy()
neck=photo[402:421,716:733].copy()
pad=photo[342:481,780:795].copy()
shaft=photo[392:430,642:717].copy()

def pushrod(img,c,s,jx,jy,bx):
    # Square slider translating out of the fixed housing.
    end=round(bx)+3
    x,y=grid(666,392,end,430)
    xx=np.minimum(714.6+(x-bx),714.6)
    src=np.where(xx>695,xx,666+(x-666)*29/(bx-19.6-666))
    col=sample(shaft,src-642+0*y,y-392+0*x)
    col-=(ease((x-675)/200)*2.7)[...,None]
    blend(img[392:430,666:end],col,ease((bx+.7-x)/1.1)*ease((x-666)/7))
    # Telescoping polished inner ram with a short shoulder at its base.
    dx=jx-bx
    dy=jy-axis
    length=math.hypot(dx,dy)
    ca,sa=dx/length,dy/length
    x1,x2=int(bx)-6,int(jx)+20
    y1,y2=int(min(jy,axis))-23,int(max(jy,axis))+24
    x,y=grid(x1,y1,x2,y2)
    t=(x-bx)*ca+(y-axis)*sa
    w=(y-axis)*ca-(x-bx)*sa
    target=img[y1:y2,x1:x2]
    col=sample(neck,16*clip((t-1)/17),axis-402+w)
    blend(target,col,ease(.5+(8.-np.abs(w))/1.25)*ease((t+1.4)/1.2)*ease(20.-t))
    # A softly varying axial environment reflection and a dark socket end.
    a=clip((t-18)/(length-18))
    col=sample(piston,40*a,axis-393+w,cv2.INTER_CUBIC)
    br=1-.059*np.sin(5*a+.002*length)*ease((length-46)/200)
    br-=.08*gauss((t-18)/2.2)+.085*gauss((t-length)/14)
    col*=br[...,None]
    tip=np.hypot(np.maximum(t-length,0),w)
    opacity=ease(.5+(16.35-tip)/1.35)*ease((t-17.7)/1.42)
    blend(target,col,opacity)
    # Shallow rounded joint on the back of the shoe. The joint is largely
    # concealed by the chrome collar in the starting alignment.
    x1,x2=int(jx)-85,int(jx)+108
    y1,y2=int(jy)-88,int(jy)+105
    x,y=grid(x1,y1,x2,y2)
    target=img[y1:y2,x1:x2]
    local_x=unproject(x,y)-unproject(jx,jy)
    h=local_x*c+(y-jy)*s
    z=(y-jy)*c-local_x*s
    r=np.hypot(np.minimum(0,h),z)
    sel=ease((h+17)/1.25)*ease((22-h)/1.3)*ease(.5+(16.35-r)/1.2)
    col=sample(photo,760.7+h,axis+z)
    col*=1-.27*s
    blend(target,col,sel)
    radius=np.hypot(x-jx,y-jy)
    tone=91.+0*x-(y-jy)*1.8+24*gauss((y-jy+7)/2.6)
    tone+=(-64*gauss((radius-13.1)/1.55)+43*gauss((radius-11.4)/.65)
           -44*gauss((radius-7.5)/.8)+25*gauss((radius-6.2)/.55))
    tone-=32*ease((radius-12.5)/2.7)
    tone+=8*np.sin(.6*x+.34*y)*ease((radius-7)/2)
    blend(target,tone[...,None]+np.array([6.,2.,-.8],'f'),
          ease((15.35-radius)/1.3)*ease((s*ca-c*sa)/.72))
    # Pad is rigid in the block's tangent frame. Dark rubber lip touches
    # the face, while bronze rim and chrome stem turn with the surface.
    p=h-shoe
    u=np.clip(p+14.35,.95,14.)
    col=sample(pad,u,axis-342+z,cv2.INTER_CUBIC)
    central=sample(pad,u,74.+.05*z)
    col+=(central-col)*(.85*s*s)
    col+=((36*gauss((p+13.5)/.87)+12*gauss((p+11.2)/2.4))*s)[...,None]
    col*=1.-.20*s
    col-=((12*s)*gauss((p+1.85)/.6))[...,None]
    width=14.1-1.25*ease((np.abs(z)-47)/19)
    m=ease((p+width+.75)/1.32)*ease((1.45-p)/1.27)*ease((67.52-np.abs(z))/1.48)
    blend(target,col,m)

def draw(theta):
    c,s=math.cos(theta),math.sin(theta)
    # Allow the shoe to ride on the upper half. The first-order term
    # keeps the ram on axis at launch. At the end the contact travels
    # toward the far end as the face comes down to horizontal.
    contact=s0-(W+shoe)*s+249*s*s+97*(1-c)**2+9*s*c
    jy=Y-(W+shoe)*s-contact*c
    jx=project(X-(W+shoe)*c+contact*s,jy)
    bx=base+.27*(jx-project(start,axis))
    img=clean.copy()
    table(img,c,s,jx)
    block(img,c,s,contact)
    pushrod(img,c,s,jx,jy,bx)
    return img

def angle(frame):
    # Smooth speed ramps, with a steady positive drive between them.
    n=114.
    accel=15.
    brake=19.
    t=min(max(0.,frame),n)
    def ramp(q,d):
        return .5*(q-d/math.pi*math.sin(math.pi*q/d))
    total=n-.5*(accel+brake)
    path=(ramp(t,accel) if t<accel else
          total-ramp(n-t,brake) if t>n-brake else t-accel/2)
    return .5*math.pi*path/total

def render(i):
    if i==0:
        return first
    # Simulate a short shutter. The static regions are bit-identical.
    times=[i-.12,i,i+.12] if 3<i<113 else [i]
    stack=[draw(angle(t)) for t in times]
    rgb=stack[0]
    if len(stack)>1:
        roi=np.s_[90:932,660:1936,:]
        rgb[roi]=((stack[0][roi].astype(np.uint16)+stack[1][roi]+stack[2][roi]+1)//3).astype('uint8')
    return np.array(Image.fromarray(rgb).resize((1280,720),resize))

def export_rgb():
    """Optionally package the saved PNGs, with no colour conversion or loss."""
    import shutil
    import subprocess
    encoder=shutil.which('ffmpeg')
    if encoder:
        subprocess.run([encoder,'-nostdin','-loglevel','error','-y',
                        '-framerate','24','-i',str(root/'frames'/'%02d.png'),
                        '-frames:v','120','-an','-c:v','libx264rgb',
                        '-threads','4','-preset','fast','-crf','0',
                        '-pix_fmt','rgb24','-movflags','+faststart',
                        str(root/'actuator.mp4')],check=True)

if __name__=='__main__':
    frames=[first]
    for i in range(1,120):
        frames.append(render(i) if i<=114 else frames[-1])
        if i%20==0:
            print('Rendered',i,flush=True)
    artifact_io.save(frames,root)
    export_rgb()
    print('Saved',len(frames),'frames.',flush=True)
