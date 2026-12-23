"""Reproject the source photograph with a jointed tool, textured bread and layered depth masks."""
from pathlib import Path
import math
import numpy as np
from PIL import Image,ImageDraw
import cv2
import artifact_io
cv2.setNumThreads(1)
root=Path(__file__).resolve().parent
S=np.asarray(Image.open(root/'first_frame.png').convert('RGB')).copy()
H,W=S.shape[:2]
rng=np.random.default_rng(72)
def f(a):return np.asarray(a,np.float32)
def u(a):return np.clip(a,0,255).astype(np.uint8)
def lerp(a,b,t):return a+(b-a)*t
def smooth(t):
    t=np.clip(t,0,1)
    return t*t*(3-2*t)
def ramp(t,a,b):return smooth((t-a)/(b-a))
def blur(a,s):return cv2.GaussianBlur(a,(0,0),s) if s>0 else a
def mask(poly,shape=(H,W),s=0.45):
    m=np.zeros(shape[:2],np.uint8)
    cv2.fillPoly(m,[np.int32(np.rint(f(poly)*16))],255,cv2.LINE_AA,4)
    return blur(m,s)
def mix(im,other,m):
    a=m[:,:,None].astype(np.float32)/255
    return u((1-a)*im+a*other+.5)
def noise(size,sigma=1):
    return rng.normal(0,sigma,size).astype('f')
def paint(im,p,c):
    cv2.fillPoly(im,[np.int32(p)],c,cv2.LINE_AA)
def rot(d):
    a=math.radians(d)
    return f([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
def project(im,source,target,size):
    M=cv2.getPerspectiveTransform(f(source),f(target))
    return cv2.warpPerspective(im,M,size,borderMode=cv2.BORDER_REPLICATE)
# Rebuild the occluded backsplash, packaging and counter.
def background():
    im=S.copy()
    y,x=np.mgrid[:370,:420].astype('f')
    tile=cv2.remap(S, (790-abs(158-x*.85)).astype('f'), (y*.94+4).astype('f'),cv2.INTER_LINEAR)
    tile=blur(tile,1.5)
    tile=tile*.64+f([61,59,59])+10*np.cos(x/78)[:,:,None]
    tile-=np.exp(-((x-270)/110)**2-((y-183)/100)**2)[:,:,None]*45
    sy=y-255+x*.033
    for lim,col in [(-5,[162,162,161]),(0,[181,181,181]),(4,[132,131,130]),(28,[170,169,169])]:
        tile=np.where((sy>lim)[:,:,None],f(col)[None,None,:]-x[:,:,None]*.06,tile)
    tile=u(tile+noise(x.shape,1.3)[:,:,None])
    wall=mask([(-1,-2),(137,-2),(139,35),(127,106),(169,115),(178,92),(267,64),(280,77),(320,80),(334,90),(357,92),(361,112),(356,134),(300,137),(270,172),(293,220),(324,226),(349,222),(348,305),(308,312),(196,296),(171,271),(-3,292)],tile.shape,1)
    wall=blur(cv2.dilate(wall,np.ones((9,9),np.uint8)),2.4)
    wall=np.maximum(wall,u(255*ramp(x,395,352)*ramp(y,322,268)))
    im[:370,:420]=mix(im[:370,:420],blur(tile,1.1),wall)
    # white carton seen at an angle, printing sampled from its exposed base
    p=Image.new("RGB",(132,436),(176,169,167))
    d=ImageDraw.Draw(p)
    d.rectangle((0,1,132,17),(140,135,133))
    d.polygon([(0,23),(132,23),(132,87),(0,83)],(189,183,181))
    d.rectangle((0,89,132,335),(45,54,89))
    d.polygon([(0,202),(132,150),(132,241),(0,281)],(52,62,103))
    d.rectangle((0,89,132,99),(142,25,40))
    d.rectangle((0,309,132,315),(166,151,114))
    d.ellipse((28,119,104,191),(156,147,134))
    d.ellipse((32,123,100,188),(142,28,44))
    d.ellipse((46,133,86,179),(188,182,168))
    d.polygon([(43,155),(65,139),(89,155),(88,161),(66,151),(45,163)],(118,31,49))
    for i in range(4):
        a=i*28+13
        for j in range(6):
            v=rng.integers(0,33)
            d.rectangle((a+int(v%9),220+j*5,a+17,222+j*5),(176,172,168))
        d.rectangle((a+7,218,a+10,250),(176,172,168))
    for j in range(3):
        d.rectangle((26+j*5,269+j*9,103-j*5,272+j*9),(160,160,167))
    fp=[(194,79),(251,77),(320,357),(265,365)]
    sp=[(251,77),(271,126),(322,305),(320,357)]
    detail=np.asarray(p).copy()
    # Paper folds and the cap of the carton
    detail[89:333]=u(f(detail[89:333])*f([.71,.68,.69]))
    cv2.ellipse(detail,(68,56),(30,21),0,0,360,(130,125,124),-1,16)
    cv2.ellipse(detail,(67,50),(29,23),0,0,360,(194,188,187),-1,16)
    cv2.ellipse(detail,(67,47),(28,21),0,0,360,(205,201,199),-1,16)
    cv2.ellipse(detail,(67,47),(25,19),0,0,360,(176,171,168),1,16)
    detail=u(f(detail)*(1+.05*np.sin(np.arange(132)[None,:,None]*.07)))
    label=project(detail,[(0,0),(131,0),(131,435),(0,435)],fp,(420,370))
    label=u(f(label)*(1-.20*np.exp(-((y-244)/80)**2))[:,:,None]+noise(y.shape,2)[:,:,None])
    carton=im[:370,:420].copy()
    paint(carton,sp,(149,145,143))
    paint(carton,[(251,81),(270,126),(268,145),(258,124)],(114,110,108))
    paint(carton,[(256,102),(253,79),(265,101),(273,126)],(176,169,163))
    paint(carton,[(271,191),(286,178),(308,265),(297,287)],(106,33,43))
    paint(carton,[(295,266),(307,242),(318,313),(310,316)],(92,88,87))
    carton=mix(carton,label,mask(fp,carton.shape))
    im[:370,:420]=mix(im[:370,:420],blur(carton,.8),u(255*ramp(y,318,306)*ramp(x,323,316)))
    # preserve original print on the visible panel
    side=mask([(270,161),(277,157),(297,222),(285,212)],im.shape,1.1)
    im=mix(im,S,side)
    seam=ramp(x,312,318)*ramp(x,324,318)*ramp(y,279,313)
    im[:370,:420]=mix(im[:370,:420],blur(im[:370,:420],1.35),u(seam*255))
    # Occluded portion of cap
    cap=S[190:279,345:412].copy()
    c=cap.copy()
    cv2.ellipse(c,(29,49),(24,18),0,0,360,(95,16,25),-1,cv2.LINE_AA)
    cv2.ellipse(c,(30,40),(23,20),0,0,360,(174,168,171),-1,cv2.LINE_AA)
    cv2.rectangle(c,(6,26),(51,40),(179,175,179),-1)
    cv2.ellipse(c,(29,26),(23,18),0,0,360,(191,190,196),-1,cv2.LINE_AA)
    sel=mask([(1,23),(33,22),(45,49),(41,69),(4,78)],c.shape,2)
    cap=mix(cap,blur(c,.85),sel)
    clear=im[190:279,345:412]
    clear[:]=mix(clear,cap,mask([(6,31),(8,16),(15,10),(28,7),(44,10),(51,18),(55,43),(62,52),(62,87),(13,88),(12,67),(12,59),(7,47)],c.shape,.6))
    return im
# Basket: inside wall, checker-woven base, then foreground lip
lip=[(173,525),(178,547),(183,557),(195,564),(215,570),(233,571),(257,568),(277,558),(292,546),(309,528),(322,502),(328,474),(327,438),(320,416),(317,397),(369,390),(375,650),(151,640),(151,529)]
rearpoly=[(188,421),(191,404),(201,400),(258,390),(291,382),(308,382),(311,401),(318,434),(321,465),(319,486),(225,517),(216,503),(202,456)]
frontpoly=[(180,532),(198,524),(277,495),(318,484),(318,511),(308,529),(277,558),(257,568),(229,570),(207,567),(184,557)]
def basket(im):
    def bez(points):
        return np.array(points)-[150,360]
    photo=im[360:640,150:370]
    y,x=np.mgrid[360:640,150:370].astype('f')
    inside=mask(bez([(177,526),(180,473),(193,445),(230,407),(276,392),(304,399),(317,407),(328,432),(334,493),(315,532),(253,588),(178,571)]),x.shape)
    edge=mask(bez(lip),x.shape)
    bot=mask(bez([(193,533),(216,488),(269,455),(291,458),(322,489),(316,542),(236,586),(192,570)]),x.shape,2)
    # narrow strips on the inner wall with staggered laps
    r=np.hypot((x-253)*.89,(y-494)*.73)
    q=np.arctan2(y-494,x-253)*10.2
    def weave(a,b):
        horiz=(np.floor(a)+np.floor(b))%2
        t=np.where(horiz,a,b)%1
        v=np.where(horiz,b,a)%1
        return 1+.11*np.cos((t-.5)*4)+.055*np.cos(v*5)+.04*np.sin(t*17)-.39*(v<.047)+.06*horiz
    pat=weave(q,(r+.74*(490-y))/20)
    tx=(x*.81-y*.55)/21; ty=(x*.54+y*.81)/17
    base=weave(tx,ty)
    l=0.79+np.clip((491-y)/113,0,.28)-.0027*(x-237)
    l+=.035*np.sin(q*25)+.04*np.sin(r*.7)+noise(x.shape,.035)
    col=pat[:,:,None]*f([170,87,37])*l[:,:,None]
    col=mix(u(col),u((base*(.83+.13*np.cos(x*.035)+noise(x.shape,.045)))[:,:,None]*f([184,117,72])),bot)
    # rim
    for width,colr in [(13,(91,42,24)),(10,(184,102,52)),(5,(211,136,76))]:
        cv2.polylines(col,[np.int32(bez([(185,461),(196,443),(213,425),(236,410),(261,402),(286,400),(305,405),(319,415),(325,426)]))],False,colr,width,cv2.LINE_AA)
    for ix,iy in [(197,442),(222,420),(251,404),(280,400),(305,405),(323,421)]:
        cv2.line(col,(ix-149,iy-365),(ix-147,iy-354),(111,56,33),2,cv2.LINE_AA)
    col=u(f(col)*(.83-.26*np.exp(-((r-47)/18)**2)+.05*np.sin(.35*x-.12*y)+.08*np.cos(.4*r))[:,:,None]+noise(x.shape,4)[:,:,None])
    # sample countertop behind upper edges
    counter=cv2.remap(im, x,377-(y-378)*.35,cv2.INTER_LINEAR)
    val=(3*np.sin(x/63)+2*np.cos(y*.046)-7*ramp(x,235,290)+noise(x.shape,.7))[:,:,None]
    counter=u(f(counter)*.35+(f([161,159,157])+val)*.65)
    use=np.maximum(mask(bez(rearpoly),x.shape),mask(bez(frontpoly),x.shape))
    use=blur(cv2.dilate(use,np.ones((9,9),np.uint8)),1)
    mm=ramp(y,367,385)*ramp(y,452,424)*ramp(x,172,194)*ramp(x,336,315)
    bg=mix(photo,counter,np.maximum(use,u(255*mm)))
    m=mask(bez([(176,535),(182,462),(193,438),(210,420),(233,404),(259,396),(287,394),(309,400),(323,412),(331,428),(335,522),(254,598),(180,570)]),x.shape,1.)
    bg=mix(bg,blur(col,.92),m)
    bg=mix(bg,photo,edge)
    bg=mix(bg,photo,mask(bez([(173,490),(183,462),(188,466),(179,527),(183,547),(205,565),(237,571),(236,594),(158,586)]),x.shape,1.4))
    # Ambient shadow of the rounded near rim on the inside
    lipshade=blur(edge,7.2)/255*(1-edge/255)*m/255
    bg=u(bg*(1-.71*lipshade[:,:,None]))
    photo[:]=bg
    return im,edge,inside
BG,LIP,INSIDE=basket(background())
# Premultiplied cutouts. Each has its own local pivot and a rigid transform.
def part(texture,a,offset=(0,0)):
    x,y,w,h=cv2.boundingRect(a)
    img=texture[y:y+h,x:x+w]
    al=a[y:y+h,x:x+w]
    return np.dstack((u(img*(al[:,:,None]/255.)+.5),al)),f([x,y])+offset
def piece(points,base=S):
    return part(base,mask(points,base.shape,.36))
def draw(im,obj,M,d,k=1):
    tex,o=obj
    h,w=tex.shape[:2]
    d=M@o+d
    pts=f([[0,0],[0,h],[w,h],[w,0]])@M.T+d
    x,y=np.maximum(0,np.floor(pts.min(0)-2)).astype(int)
    r,b=np.minimum([W,H],np.ceil(pts.max(0)+2)).astype(int)
    if x>=r or y>=b:return
    dst=im[y:b,x:r]
    p=cv2.warpAffine(tex,np.column_stack([M,d-[x,y]]),(r-x,b-y))
    a=1-p[:,:,3:4].astype('f')*(1/255)
    dst[:]=u(dst*a+p[:,:,:3]*k+.5)

# parallel finger mechanism
farbar=piece([(190,98),(258,74),(265,72),(274,77),(277,95),(272,110),(233,125),(197,132)])
farbase=piece([(229,137),(251,125),(269,109),(295,102),(295,129),(262,163),(239,169)])
farpad=piece([(259,77),(277,80),(311,84),(320,95),(350,96),(354,99),(355,122),(352,127),(309,130),(299,127),(268,158),(250,141),(251,127),(267,116),(276,107),(263,98)])
nearpad=piece([(280,266),(290,256),(305,252),(315,243),(319,233),(334,230),(376,225),(380,229),(381,250),(377,257),(344,263),(342,279),(316,282),(296,304),(286,302)])
nearinner=piece([(233,208),(252,196),(281,217),(285,224),(295,230),(313,242),(311,252),(292,257),(269,244),(247,236)])
nearbar=piece([(195,245),(204,246),(285,265),(294,274),(292,302),(281,301),(207,288),(203,277)])
# exposed black coupling beneath the housing
cap=np.zeros((320,400,3),np.uint8)
paint(cap,[(136,150),(176,111),(231,124),(270,190),(251,240),(213,259),(168,249)],(8,12,12))
cv2.circle(cap,(181,184),70,(17,22,22),-1,cv2.LINE_AA)
cv2.circle(cap,(181,184),60,(11,13,14),-1,cv2.LINE_AA)
mount=part(cap,blur(u((cap[:,:,0]>0)*255),.6))
palm=piece([(109,145),(124,118),(150,117),(172,122),(196,122),(208,116),(235,123),(248,135),(254,165),(255,197),(217,228),(157,221),(131,201)])
pin=piece([(145,221),(155,216),(195,222),(206,231),(206,247),(177,265),(155,265),(143,256)])
def forearm():
    # carry the tube shading along its axis, with an annular connector
    y,x=np.mgrid[-95:362,-540:230].astype('f')
    sy=y+x.clip(max=0)*.105
    ext=cv2.remap(S,(23+21*np.sin(x*.03))*ramp(x,0,-28),sy.clip(139,280),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    for ix,wide,lum in [(-147,65,.68),(-143,45,.83),(-137,4,.46),(-131,2,1.52),(-98,5,1.44),(-92,2,.3),(-87,3,.7)]:
        m=ramp(abs(x-ix-.065*(sy-221)),wide/2+1.1,wide/2-1.1)
        ext=u(ext*(1+(lum-1)*m[:,:,None]))
    ext[95:,540:]=S[:362,:230]
    # tube and the sensor bracket mounted above the wrist
    a=mask(f([[-540,193],[-8,137],[78,130],[90,123],[116,126],[140,139],[182,135],[200,160],[200,247],[169,264],[143,265],[0,285],[-540,342]])+[540,95],ext.shape)
    shape=[(-60,116),(-60,-45),(-40,-54),(113,-54),(134,-44),(134,39),(121,130),(90,122),(83,133),(77,135),(-36,139)]
    cam=mask(f(shape)+[540,95],ext.shape)
    camimg=cv2.remap(S,abs(x),abs(y),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    camimg=u(camimg*(1-.23*ramp(-x,39,44)-.13*ramp(-y,38,54))[:,:,None])
    camimg=mix(camimg,blur(camimg,5),u(ramp(-y,0,20)*220))
    ext=mix(ext,camimg,cam)
    return part(ext,np.maximum(cam,a),f([-540,-95]))
tube=forearm()
pivot=f([179,188])
gcenter=f([345,176])
def robotPose(p,theta,grip,scale):
    M=rot(theta)*scale
    d=f(p)-M@gcenter
    joint=d+M@pivot
    # tube sweeps about a proximal rotary axis
    angle=np.degrees(np.arctan2(joint[1]-188,joint[0]+405))
    B=rot(angle)*scale
    def fixed(obj):return (obj,M,d)
    def hinge(obj,q,a):
        q=f(q)
        T=M@rot(a)
        return (obj,T,d+(M-T)@q)
    def parallel(obj,q,r,a):
        return (obj,M,d+M@(rot(a)@f(r)-r))
    near=-30*grip
    far=34*grip
    behind=[hinge(farbar,[196,100],far),hinge(farbase,[235,142],far),
            parallel(farpad,None,f([69,-23]),far)]
    above=[(tube,B,joint-B@pivot),fixed(mount),hinge(nearinner,[233,205],near),
           parallel(nearpad,None,f([86,16]),near),hinge(nearbar,[201,255],near),fixed(palm),fixed(pin)]
    return behind,above
def robot(im,p,theta,grip,scale=1):
    bot,top=robotPose(p,theta,grip,scale)
    for seg in bot+top:draw(im,*seg)
# Rectify the top crust and the pore pattern from the front of the rear slice.
def breadmap(n):
    y,x=np.mgrid[:140,:160].astype('f')
    v=x/159
    z=y/139
    rr=cv2.remap(S,218+v*75+3*np.sin(y*.12),440-8*v+17*np.sin(z*8+v*1.9),cv2.INTER_LINEAR)
    if n:rr=rr[:,::-1]
    dist=np.minimum(np.minimum(x,159-x),np.minimum(y,139-y))
    gr=blur(noise(x.shape,5),.52)+blur(noise(x.shape,16),2.5)
    holes=blur((rng.random(x.shape)<.038).astype('f'),.82)
    gr+=-61*holes+5*np.sin(v*5)+5*np.sin(z*4)
    face=f(rr)*1.1+gr[:,:,None]
    crust=f([46,20,7])+gr[:,:,None]*.73
    a=(ramp(dist+.25*gr,1,12)*.58+.42*ramp(dist,2,33))[:,:,None]
    face=u(lerp(crust,face,a))
    toppts=([(192,404),(305,383),(310,397),(190,419)],[(183,532),(314,486),(315,508),(185,555)])[n]
    tex=project(S,toppts,[(0,0),(159,0),(159,31),(0,31)],(160,32))
    gy,gx=np.mgrid[:32,:160].astype('f')
    top=f(tex)+(8*np.exp(-((gy-2)/3)**2)+3*np.sin(gx*.055)+noise(gx.shape,3.1))[:,:,None]
    top=top*(1.48 if not n else 1.15)+f([9,4,1])
    top[:2]+=8
    return (face,u(top),u(crust[:,:28]*.95))
breadtextures=[breadmap(0),breadmap(1)]
rest=[f([251,400]),f([250,520])]
# pairs of corners, from the rear edge down the visible face
corners=[f([(190,403),(307,381),(188,420),(312,396),(225,527),(326,503)])-rest[0],
         f([(180,531),(318,483),(184,558),(318,510),(215,593),(321,545)])-rest[1]]
upright=[f([(-68,-7),(63,-15),(-65,13),(66,5),(-53,112),(69,104)]),
         f([(-73,0),(63,-23),(-69,22),(68,-1),(-48,116),(69,93)])]
aligned=[f([(-60,-7),(58,-11),(-59,11),(60,7),(-55,106),(57,102)]),
         f([(-63,-8),(60,-12),(-61,12),(62,8),(-57,110),(59,106)])]
slots=[f([493,282]),f([496,325])]
def breadgeo(n,t):
    start,finish,drop=times[n]
    r=ramp(t,start,start+10)
    z=ramp(t,start+5,finish)
    g=lerp(lerp(corners[n],upright[n],r),aligned[n],z)
    return g,r,z
def bread(im,n,t,cp,held):
    start,finish,drop=times[n]
    g,r,z=breadgeo(n,t)
    # pose relative to the contact point until the grip opens
    p=rest[n].copy()
    if t>=start:
        if t<drop:
            p=f(cp)-f([0,2])
        else:
            h=slots[n][1]-endY[n]
            fall=np.clip((t-drop)/3.45,0,1)
            p=f([slots[n][0],endY[n]+h*fall*fall-1.7*np.exp(-((t-drop-4.2)/.51)**2)+push(t)*17])
    pts=g+p
    x,y=np.floor(pts.min(0)-11).astype(int)
    w,h=np.ceil(pts.max(0)+11-[x,y]).astype(int)
    pts-=[x,y]
    dst=im[y:y+h,x:x+w]
    shape=(h,w)
    cy,cx=np.mgrid[y:y+h,x:x+w].astype('f')
    # light falls off at the basket and in the recess of the toaster
    light=(.76 if n==0 else .4)+(.45 if not n else .81)*r-.04*z
    level=light*(1-.38*ramp(cy,460,546))*(1-.37*ramp(cy,299+43*n,321+43*n)*z)
    level*=1-.25*ramp(cy,311+43*n,320+43*n)*z
    level*=1-.34*held*np.exp(-((cx-p[0]+19)/44)**2-((cy-p[1]-14)/42)**2)
    tex=breadtextures[n]
    patch=np.zeros_like(dst)
    A,B,C,D,E,F=pts
    for k,quad in [(2,[A,C,E,E+A-C]),(0,[C,D,F,E]),(1,[A,B,D,C])]:
        q=f(quad)
        height,width=tex[k].shape[:2]
        partimg=project(tex[k],[(0,0),(width-1,0),(width-1,height-1),(0,height-1)],q,(w,h))
        if k==1:
            l=(.59 if not n else .76)+r*(.69 if not n else .44)
            value=partimg*(l*(1-.26*held*np.exp(-((cx-p[0])/36)**2)))[:,:,None]
        else:value=partimg*level[:,:,None]
        patch=mix(patch,u(value),cv2.dilate(mask(q,shape,.12),np.ones((5,5),np.uint8)) if k!=1 else mask(q,shape,.22))
    # slightly rounded baked edges
    poly=f([A,B,D,F,E,E+A-C,C])
    outer=cv2.convexHull(poly)[:,0]
    alpha=mask(outer,shape,.25)
    alpha=blur(cv2.morphologyEx(alpha,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))),.55)
    if z>.5:
        line=319+43*n-(cx-493)*.036
        alpha=u(alpha*ramp(cy,line+1,line-1))
    if r<1:
        alpha=u(alpha*(1-rim[y:y+h,x:x+w]/255.*(1-ramp(t,start+1,start+6))))
        blend=ramp(t,start-1,start+4)
        if blend<1:
            am=origAlpha[n][y:y+h,x:x+w]
            old=cv2.warpAffine(S,f([[1,0,x*-1+p[0]-rest[n][0]],[0,1,y*-1+p[1]-rest[n][1]]]),(w,h))
            am=cv2.warpAffine(am,f([[1,0,p[0]-rest[n][0]],[0,1,p[1]-rest[n][1]]]),(w,h))
            patch=mix(patch,old,u(am*(1-blend)))
            alpha=u(lerp(f(am),f(alpha),blend))
    dst[:]=mix(dst,blur(patch,.45),alpha)

rim=np.zeros((H,W),np.uint8)
rim[360:640,150:370]=LIP
origAlpha=[mask(p) for p in (rearpoly,frontpoly)]
# Timed interpolants with matched velocities. Coordinates refer to the pinch center.
times=[(16,35,42),(67,88,95)]
endY=[242,286]
def push(t):return ramp(t,105,111)
def curve(t,keys):
    for k0,k1 in zip(keys,keys[1:]):
        if t<=k1[0]:
            T=k1[0]-k0[0]
            a=np.clip((t-k0[0])/T,0.,1.)
            return lerp(f(k0[1:3]),f(k1[1:3]),smooth(a))+a*(1-a)*T*((1-a)*f(k0[3:])-a*f(k1[3:]))
    return f(keys[-1][1:3])
def function(t,points):
    v=points[0][1]
    for (a,x),(b,y) in zip(points,points[1:]):
        v+=(y-x)*ramp(t,a,b)
    return v
path=[
 (0,345,176,0,0),(6,282,261,-14,25),(12,251,402,0,0),
 (16,251,402,0,0),(22,267,264,7,-32),(28,353,147,24,-3),
 (32,453,149,19,6),(35,493,180,0,15),(41,493,244,0,0),
 (42,493,244,0,0),(47,478,146,-14,-10),(51,373,151,-31,12),
 (56,260,269,-9,34),(63,250,522,0,0),(67,250,522,0,0),
 (74,263,326,6,-40),(80,334,165,22,-6),(85,464,176,20,11),
 (88,496,218,0,17),(94,496,288,0,0),(95,496,288,0,0),
 (99,533,205,23,-9),(102,623,224,24,17),(105,661,298,0,0),
 (111,653,363,0,0),(116,618,192,-24,-38),(119,561,115,0,0)]
def pose(t):
    p=curve(t,path)
    a=function(t,[(0,0),(12,51),(16,51),(34,60),(43,60),(52,44),(62,50),(67,50),(88,61),(96,61),(105,68)])
    grip=function(t,[(0,0),(6,.11),(12,.22),(16,1),(41,1),(44,.18),(53,.16),(63,.27),(67,1),(94,1),(97,.23),(104,.87)])
    s=function(t,[(0,1),(12,1.01),(16,1.01),(26,1.065),(39,.93),(44,.93),(51,1.055),(63,1.09),(67,1.09),(79,1.13),(94,.97),(105,.99),(111,.99),(120,1.04)])
    return p,a,grip,s

lever=piece([(629,336),(635,337),(640,342),(642,351),(640,359),(635,365),(628,366),(625,363),(625,340)])
def activate(im,t):
    v=push(t)
    if v<=0:return
    # reveal the countertop as the external lever travels in its vertical guide
    plate=im[320:450,602:658]
    y,x=np.mgrid[320:450,602:658].astype('f')
    m=ramp(x,629,633)*ramp(y,331,337)*ramp(y,381,368)
    repl=cv2.remap(im,648+.32*(x-633),y,cv2.INTER_LINEAR)
    plate[:]=mix(plate,repl,u(m*255))
    # contact shadow and stem behind the moving handle
    lx,ly=631-8*v,352+65*v
    s=ramp(v,0,.32)*np.exp(-((x-lx-2)/12)**2-((y-ly-10)/18)**2)
    plate[:]=u(plate*(1-.27*s[:,:,None])+.5)
    pts=[(lx-3,ly-10),(lx+3,ly-6),(lx+1,ly+11),(lx-8,ly+9)]
    paint(im,pts,(142,136,134))
    draw(im,lever,rot(0),f([-8*v,65*v]),1-.18*v)
    led=ramp(t,110,111.4)
    if led:
        yy,xx=np.mgrid[455:507,544:605]
        r2=((xx-577)+.07*(yy-484))**2+(yy-485)**2
        glow=(np.exp(-r2/5)+.33*np.exp(-r2/33))[:,:,None]
        panel=im[455:507,544:605]
        panel[:]=u(panel+glow*f([194,48,10])*led)
        # faint light just inside the two slots
        y,x=np.mgrid[285:379,414:574]
        re=0
        for i in range(2):
            re+=np.exp(-((y-316-43*i+(x-493)*.035)/5)**2)*ramp(x,420,446)*ramp(x,566,544)
        area=im[285:379,414:574]
        area[:]=u(area+re[:,:,None]*f([29,6,0])*ramp(t,111,119))
def shadows(im,t,p,theta,g,s):
    # blurred penumbrae on counter, package and appliance
    shade=np.zeros((180,240),np.float32)
    def spot(pos,rx,ry,intensity,angle=0):
        if intensity<.001:return
        x,y=pos
        cv2.ellipse(shade,(int(x*.25),int(y*.25)),(int(rx*.25),int(ry*.25)),int(angle),0,360,float(intensity),-1)
    wrist=p+rot(theta)@(pivot-gcenter)*s
    q=ramp(t,0,8)
    spot(wrist+[10,139],131,61,.14*q,18)
    spot([wrist[0]-179,wrist[1]+155],168,66,.125*q,-7)
    h=ramp(p[0],310,480)
    elev=(p[1]-152-164*(1-h))
    radius=max(0,min(1,(elev+75)/190))
    spot(p+[15,115-46*radius],73,38,(.08+.145*radius)*q,5)
    for n,(start,finish,drop) in enumerate(times):
        if start<=t<drop:
            spot(p+[16,162-40*radius],76,31,.18*ramp(t,start,start+4)*(1-ramp(t,drop-4,drop)),0)
    sh=cv2.resize(blur(shade,4.7),(W,H),interpolation=cv2.INTER_LINEAR)
    patch=im
    patch[:]=u(patch*(1-sh[:,:,None])+.5)
def render(t):
    if t<=0:return S.copy()
    im=BG.copy()
    p,theta,grip,s=pose(t)
    # ambient occlusion inside basket from the two slices
    patch=im[360:640,150:370]
    y,x=np.mgrid[360:640,150:370].astype('f')
    ao=(1-ramp(t,16,22))*.55*np.exp(-((y-474)/61)**2)+(1-ramp(t,67,72))*.39*np.exp(-((y-512)/52)**2)
    patch[:]=u(patch*(1-(INSIDE/255*ao)[:,:,None]))
    if t<16:
        patch[:]=cv2.addWeighted(S[360:640,150:370],1-ramp(t,7,16),patch,ramp(t,7,16),0)
    activate(im,t)
    shadows(im,t,p,theta,grip,s)
    bot,top=robotPose(p,theta,grip,s)
    light=1+.085*np.sin(theta*.021)+.06*ramp(300-p[1],40,147)*ramp(t,0,10)
    def far():
        for seg in bot:draw(im,*seg,light)
    if t<46:far()
    for i in range(2):
        if i==1 and 46<=t<98:far()
        start,finish,drop=times[i]
        if t<start-1:
            x0,y0,x1,y1=175,375,331,580
            reg=im[y0:y1,x0:x1]
            src=S[y0:y1,x0:x1]
            if i==1 and t>start-19 or i==0:
                occ=np.exp(-((x[15:220,25:181]-p[0]+30)/78)**2-((y[15:220,25:181]-p[1]-48)/62)**2)
                src=u(src*(1-.22*occ[:,:,None])+.5)
            reg[:]=mix(reg,src,origAlpha[i][y0:y1,x0:x1])
        else:
            held=grip*ramp(t,start-5,start)*(1-ramp(t,drop,drop+4))
            bread(im,i,t,p,held)
        # The nearby slice throws a soft shadow into the other opening.
        if i==0 and t>77:
            yy,xx=np.mgrid[255:330,413:582]
            shade=np.exp(-((xx-p[0])/85)**4-((yy-p[1]-65)/54)**2)
            region=im[255:330,413:582]
            region[:]=u(region*(1-.29*shade[:,:,None])+.5)
    if t>=98:far()
    for seg in top:draw(im,*seg,light)
    if t<3:
        # retain original details at the instant the wrist starts rotating
        stay=(1-ramp(t,0,3))*.58
        im[:360,:420]=cv2.addWeighted(im[:360,:420],1-stay,S[:360,:420],stay,0)
    return im

def sequence():
    # Integrate a short exposure at the faster portions of each move.
    frames=[S.copy()]
    for i in range(1,120):
        mid=render(i)
        a=pose(i-.5)
        b=pose(i+.5)
        speed=np.linalg.norm(b[0]-a[0])+abs(a[1]-b[1])*1.5+abs(a[2]-b[2])*45
        if speed>4 or 42<=i<=46 or 95<=i<=99:
            h=min(.119,3.7/speed) if speed>0 else .10
            side=cv2.addWeighted(render(i-h),.5,render(i+h),.5,0)
            mid=cv2.addWeighted(side,.59,mid,.41,0)
        frames.append(mid)
    return frames
if __name__=='__main__':
    frames=sequence()
    artifact_io.save(frames,root)
