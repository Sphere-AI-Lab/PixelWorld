"""Image-space articulated manipulation and a folded, tearing paper surface."""
from pathlib import Path
import numpy as np
import cv2 as cv
from PIL import Image
import artifact_io
cv.setNumThreads(1)
root=Path(__file__).resolve().parent
W,H=1280,720
src=np.array(Image.open(root/'first_frame.png').convert('RGB').resize((W,H), Image.Resampling.LANCZOS))
rng=np.random.default_rng(1984)
def u8(a):return np.clip(a,0,255).astype(np.uint8)
def blur(a,s):
    return cv.GaussianBlur(a,(0,0),s) if s else a
def mix(a,b,m):
    if m.ndim==2 and a.ndim==3:m=m[...,None]
    return (a+(np.float32(b)-a)*m).astype(a.dtype)
def clip(a):return np.clip(a,0,1)
def ease(a):
    a=clip(a)
    return a*a*(3-2*a)
def poly(shape,pts,ofs=(0,0)):
    m=np.zeros(shape[:2],np.uint8)
    cv.fillPoly(m,[np.int32((np.array(pts)-ofs)*16)],255,lineType=cv.LINE_AA,shift=4)
    return m
def path(a,pts,c,w):
    cv.polylines(a,[np.int32(np.array(pts)*16)],False,c,w,cv.LINE_AA,4)
def feather(m,k,s):
    return blur(cv.dilate(m,np.ones((k,k),np.uint8)),s).astype('f')/255
def sample(a,x,y):
    return cv.remap(a,np.float32(x),np.float32(y),cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
def plate():
    bg=src.copy()
    y,x=np.mgrid[:H,:W].astype('f')
    def patch(a,pts,k=5,s=1.6):
        nonlocal bg
        bg=mix(bg,a,feather(poly(bg.shape,pts),k,s))
    # tile return, grout and shading behind the left arm
    value=140+.058*x+.044*(y-395)-10*np.exp(-((x-205)**2+(y-326)**2)/9400)
    value+=4*np.sin(x*.033+y*.021)+2*np.cos(.053*x-.031*y)
    side=ease((y-295-1.1*x)/12)
    value-=side*(16+.02*x)
    value+=6*np.exp(-((x-45)**2+(y-480)**2)/6500)
    wall=u8(value[...,None]+[1,0,1])
    for pts,c,w in [
        ([(0,301),(177,305),(345,310)],(31,30,32),3),
        ([(0,321),(400,329)],(67,63,66),1),
        ([(81,388),(388,394)],(62,58,58),2),
        ([(127,436),(420,443)],(64,62,62),1),
        ([(161,479),(386,485)],(58,56,56),1),
        ([(192,515),(392,521)],(72,69,65),1),
        ([(219,542),(377,547)],(76,71,69),1),
        ([(0,157),(98,245),(195,356),(283,469),(351,569)],(45,43,42),2),
        ([(164,200),(259,340),(360,496),(410,570)],(29,26,25),3),
        ([(309,250),(356,351)],(27,24,23),3),
        ([(0,258),(87,345),(214,475),(300,569)],(60,58,58),2),
        ([(0,297),(124,431),(246,567)],(64,61,59),2),
        ([(0,380),(124,431)],(25,23,25),3),
        ([(0,497),(224,636)],(17,17,20),4),
        ([(0,609),(87,390)],(14,13,15),4),
        ([(37,720),(148,448)],(14,13,15),3),
        ([(100,720),(186,497)],(22,21,24),2),
        ([(157,720),(220,539)],(29,28,30),2)]:
        path(wall,pts,c,w)
    # swept metal hose section with grooved highlights
    t=np.linspace(0,1,380)
    p=(1-t)**3*np.array([[111],[230]])+3*t*(1-t)**2*np.array([[146],[290]])+3*t*t*(1-t)*np.array([[191],[364]])+t**3*np.array([[283],[381]])
    v=np.gradient(p,axis=1)
    dl=np.linalg.norm(v,axis=0)
    n=v[::-1]*[[-1],[1]]/dl
    ar=dl.cumsum()
    for b in range(-12,12):
        line=p+n*b
        col=72+23*np.cos(.27*b)+25*np.exp(-((b+3)/2)**2)+23*np.sin(1.20*ar+.06*b*b)+6*np.cos(.45*b+2*ar)
        for i in range(1,len(ar)):
            c=int(col[i])
            cv.line(wall,tuple(np.int32(line[:,i-1]*8)),tuple(np.int32(line[:,i]*8)),(c+3,c,c-5),2,cv.LINE_AA,3)
    wall=blur(wall,1.18)
    patch(wall,[(0,243),(80,253),(105,239),(136,250),(216,223),(297,250),(332,288),(338,317),(255,335),(215,340),(220,361),(258,374),(262,396),(353,463),(346,529),(240,564),(224,598),(0,620)],7,6)
    # back wall behind the right tool
    value=153+.036*(x-700)+.028*(y-450)-21*np.exp(-((x-638)**2+(y-507)**2)/2516)-18*np.exp(-((x-867)**2+(y-565)**2)/6600)+3*np.sin(x*.04+y*.03)
    wall=u8(value[...,None]+[0,-1,4])
    for pts,c,w in [
        ([(590,447),(960,453)],(42,41,44),2),
        ([(581,488),(943,494)],(49,47,47),2),
        ([(580,524),(930,529)],(58,57,60),2),
        ([(590,552),(946,558)],(64,60,60),1),
        ([(644,398),(639,575)],(17,16,21),3),
        ([(741,363),(697,577)],(24,23,26),3),
        ([(827,397),(757,577)],(28,26,26),3),
        ([(925,384),(817,578)],(32,31,32),3)]:
        path(wall,pts,c,w)
    patch(blur(wall,1.0),[(617,421),(684,410),(781,425),(942,462),(898,576),(725,577),(650,519),(607,516)],3,5)
    # uncovered floor and bin liner
    floor=sample(src,x+8,y+45)
    floor=u8(floor.astype('f')-8)
    patch(floor,[(727,578),(880,580),(885,616),(727,602)],3,1)
    b=sample(src,np.minimum(1254-x+.027*(y-570),549),y-2)
    b=u8(b.astype('f')*[.82,.86,.90])
    patch(b,[(605,524),(719,526),(746,529),(746,602),(723,614),(691,595),(639,589),(610,575)],1,1.3)
    # dark interior behind the waste paper
    top=526+.013*(x-650)
    rim=u8(np.array([29,72,99])+np.exp(-((y-top-2)/1.5)**2)[...,None]*[45,36,33] + np.sin(x*.124)[...,None]*3)
    bg=mix(bg,rim,ease((y-top+2)/2)*ease((544-y)/7)*ease((x-604)/18)*ease((727-x)/5))
    
    m=poly(bg.shape,[(561,556),(617,537),(703,537),(718,551),(719,610),(680,607),(648,589),(616,573),(591,572),(568,578)])
    col=clip((y-543)/58)
    interior=u8([15,69,92]+col[...,None]*[-9,-41,-49]+(5*np.sin(.27*x+.09*y)+4*np.sin(.16*x-.15*y))[...,None])
    bg=mix(bg,interior,blur(m,4).astype('f')/255)
    # rounded bin lip
    bx=np.minimum(732+.078*(y-547),738)
    d=np.sqrt(np.maximum(0,x-(bx-16))**2+np.maximum(0,542-y)**2)-16
    inner=clip(-d/13)
    val=8*np.sin(x*.45+y*.17)+3*np.sin(.147*x-.2*y)
    bag=u8((np.array([60,121,158])+(val[...,None]*.58)-inner[...,None]*[42,60,71]-ease((y-543)/47)[...,None]*[6,27,33])+np.exp(-((d+2)/1.2)**2)[...,None]*[31,30,25])
    m=ease((1-d)/2.5)*ease((x-592)/18)*ease((618-y)/14)*np.maximum(ease((557-y)/16),ease((x-706)/12))
    bg=mix(bg,blur(bag,.9),m)
    m=ease((x-bx)/5)*ease((753-x)/6)*ease((y-569)/10)*ease((635-y)/15)
    bg=mix(bg,sample(src,x+35,606+(y-564)*.7),m)
    # Continue the tile and the bin behind the loose edge.
    hidden=sample(bg,np.minimum(x-35,489),y)
    hidden=mix(hidden,sample(bg,np.maximum(x+62,603),y),ease((x-522)/22))
    hidden=mix(hidden,sample(bg,x+74,y),ease((x-520)/7)*ease((y-520)/5))
    m=poly(bg.shape,[(491,495),(599,495),(596,550),(491,551)])
    bg=mix(bg,hidden,blur(m,1.2).astype('f')/255)
    # ceramic side of tank and bowl
    edge=946-.91*(y-455)+.002*(y-455)**2
    edge=np.where(y<570,edge,874+.18*(y-570))
    a=108+.127*(x-890)+.16*(612-y)+12*ease((x-984)/130)
    a+=16*np.exp(-((x-1100)**2+(y-462)**2)/16000)
    a-=15*np.exp(-((x-edge)/14)**2)
    ceramics=a[...,None]+[6,5,10]
    ry=573-.17*(x-959)
    ceramics+=ease((y-ry)/41)[...,None]*[57,53,44]
    ceramics+=ease((x-963-.31*(y-575))/24)[...,None]*ease((y-ry)/14)[...,None]*[54,52,40]
    ceramics-=np.exp(-((y-ry-5)/13)**2)[...,None]*[18,18,18]
    ceramics+=ease((y-603+.2*(x-1100))/86)[...,None]*[9,8,12]
    m=poly(bg.shape,[(831,475),(971,409),(1076,432),(1133,453),(1236,487),(1280,564),(1280,720),(1119,720),(1094,651),(978,614),(948,654),(886,662),(864,583),(841,579)])
    m=blur(m,9).astype('f')/255*ease((x-edge+8)/10)
    bg=mix(bg,u8(ceramics),m)
    # fill only small gaps near junction
    tex=blur(rng.normal(0,1.65,(H,W)).astype('f'),.62)
    return u8(bg.astype('f')+tex[...,None]*np.any(bg!=src,axis=2)[...,None]+.5)
bg=plate()

# A small affine cutout compositor. Separate the two sets of links so
# the page can pass between the pads even when the jaws overlap.
def T(x,y):return np.array([[1.,0,x],[0,1.,y],[0,0,1]])
def R(deg,s=1):
    c=np.cos(np.deg2rad(deg))*s
    d=np.sin(np.deg2rad(deg))*s
    return np.array([[c,-d,0],[d,c,0],[0,0,1]])
def part(pts,holes=(),soft=.83,im=src,ofs=(0,0),dark=0):
    x,y=np.int32(np.min(pts,axis=0))-5
    w,h=np.int32(np.max(pts,axis=0))+6-[x,y]
    m=poly((h,w),pts,(x,y))
    for hole in holes:
        m=cv.subtract(m,poly((h,w),hole,(x,y)))
    rgb=cv.warpAffine(im,np.float32(T(ofs[0]-x,ofs[1]-y)[:2]),(w,h),borderMode=cv.BORDER_REPLICATE)
    if dark:
        edge=255-cv.erode(m,np.ones((3,3),np.uint8))
        rgb=mix(rgb,np.minimum(rgb,dark),edge.astype('f')/310)
    m=blur(m,soft)
    return np.dstack([rgb,m]),T(x,y)
def stamp(dst,cut,A,light=1.):
    im,base=cut
    M=A@base
    h,w=im.shape[:2]
    corn=M@np.array([[0,w,0,w],[0,0,h,h],[1,1,1,1]])
    x,y=np.maximum(0,np.floor(corn[:2].min(axis=1)).astype(int))
    x1,y1=np.minimum([W,H],np.ceil(corn[:2].max(axis=1)).astype(int))
    if x>=x1 or y>=y1:return
    roi=dst[y:y1,x:x1]
    q=cv.warpAffine(im,(T(-x,-y)@M)[:2],(x1-x,y1-y))
    m=q[:,:,3]
    rgb=q[:,:,:3]
    if light!=1:rgb=cv.convertScaleAbs(rgb,alpha=light)
    m3=cv.cvtColor(m,cv.COLOR_GRAY2BGR)
    roi[:,:,:3]=cv.add(cv.multiply(rgb,m3,scale=1/255),cv.multiply(roi[:,:,:3],255-m3,scale=1/255))
    roi[:,:,3]=cv.add(m,cv.multiply(roi[:,:,3],255-m,scale=1/255))

# wrist, forearm, cable and their negative spaces
rightOutline=[(672,497),(685,493),(687,482),(704,466),(716,462),(729,472),(748,472),(753,470),(763,473),(839,474),(849,475),(868,487),(939,489),(960,477),(985,462),(1014,451),(1032,449),(1052,451),(1072,458),(1096,474),(1138,475),(1164,481),(1187,495),(1202,513),(1207,537),(1220,545),(1244,571),(1280,575),(1312,575),(1312,742),(1156,742),(1113,639),(1094,640),(1053,633),(985,608),(918,583),(922,607),(925,637),(917,639),(912,608),(905,583),(898,567),(866,580),(840,592),(813,596),(777,597),(731,592),(720,589),(693,580),(678,570),(672,567)]
eye=[[(960,485),(992,468),(1019,459),(1034,458),(1055,462),(1071,469),(1078,474),(1041,476),(995,481)],[(736,568),(779,574),(799,588),(760,589),(736,584)],[(819,554),(841,554),(852,563),(859,574),(827,586),(817,574)],[(845,553),(860,547),(880,542),(890,550),(862,572)]]
# Extend the forearm past the field of view along its long axis.
yr,xr=np.mgrid[:790,:1480].astype('f')
extra=np.maximum(0,yr-716)
armtex=sample(src,xr-extra*.51,np.minimum(yr,717))
rightOutline=[(1470 if x==1312 else (1175 if x==1156 else x),780 if y==742 else y) for x,y in rightOutline]
right=part(rightOutline,eye,1.17,armtex)
del armtex,xr,yr,extra
# Continue the cropped left housing around its flange and use the opposite
# forearm as a source for white enamel, curved joint, cable and clamp.
x0=-880
yy,xx=np.mgrid[:790,x0:220].astype('f')
sx=841+(-113-xx)*.68
sy=530+(yy-391)*.69
sx+=np.maximum(sy-712,0)*-.48
tex=sample(src,sx,sy)
leftim=u8(tex.astype('f')*[.7,.68,.643]+6)
nose=sample(src,np.maximum(0,xx),yy)
vv=clip((-xx)/100)
nose=u8(nose.astype('f')*(1-.135*vv[...,None])+vv[...,None]*[-2,1,2])
leftim=np.where(((xx>=-116)&(yy<505))[...,None],nose,leftim)
# bevels, aluminum face and lower black panel
for j in range(3):
    a=leftim[:,:,j]
    f=ease((-xx-3)/12)*ease((xx+120)/5)
    paint=146+yy*.02+xx*.17-2*j-12*ease((yy-380)/45)
    paint-=ease((yy-428+.022*xx)/6)*63
    paint-=ease((yy-448+.04*xx)/5)*51
    paint-=ease((312-yy+.055*xx)/6)*119
    paint+=6*ease((xx+20)/20)-4*ease((xx+14)/6)
    paint+=8*np.exp(-((xx+104)/2.5)**2)*ease((426-yy)/5)
    paint+=5*np.exp(-((yy-421)/7)**2)
    paint+=9*np.exp(-((yy-475)/14)**2)*ease((xx+120)/20)
    paint+=1.4*np.sin(yy*.034+xx*.13)+1.1*np.sin(.19*yy)
    paint-=44*ease((-xx-107)/6)
    for px,py in [(-83,334),(-84,409),(-50,337)]:
        paint-=48*np.exp(-((xx-px)**2+(yy-py)**2)/10)
    # Match the finish to the portion of the housing visible at frame zero.
    flank0=src[np.minimum(yy.astype(int),H-1),5,j]
    paint=mix(paint,flank0,.82*ease((xx+75)/70))
    paint+=.8*np.sin(.184*xx+.13*yy)
    a[:]=mix(a,u8(paint),f)
# reflected outline of left arm
flank=[(-116,311),(-131,316),(-150,329),(-258,331),(-297,305),(-334,285),(-366,277),(-394,274),(-426,278),(-457,291),(-492,311),(-538,311),(-582,321),(-620,346),(-647,379),(-651,399),(-704,458),(-861,461),(-861,771),(-618,771),(-514,547),(-482,548),(-438,540),(-328,502),(-228,466),(-235,538),(-222,541),(-205,454),(-187,446),(-125,486),(-115,479)]
lhole=[(-286,323),(-349,294),(-383,288),(-412,290),(-453,306),(-419,312),(-366,314)]
lbody=[(-113,483),(-35,505),(2,507),(51,499),(110,485),(132,485),(151,492),(197,449),(196,431),(202,421),(198,410),(201,387),(192,361),(143,324),(124,327),(118,334),(75,335),(73,315),(30,308),(28,288),(0,286),(-107,292)]+flank
left=part(lbody,[lhole],1.37,leftim,(x0,0))
del flank0,leftim,nose,tex,yy,xx,sx,sy,f,paint,vv,a
# driven links, return links and pads
L1=part([(111,294),(114,286),(206,254),(215,270),(203,283),(122,316)],dark=55)
L2=part([(178,351),(208,321),(229,292),(241,282),(248,291),(218,340),(195,367)],dark=65)
L3=part([(203,261),(209,253),(219,256),(241,275),(273,276),(280,292),(314,295),(320,299),(320,313),(246,314),(244,300),(232,298),(208,278)],dark=55)
L4=part([(121,512),(130,509),(145,514),(224,530),(234,537),(228,550),(130,531),(121,526)],dark=60)
L5=part([(183,458),(196,444),(263,499),(255,515)],dark=55)
L6=part([(217,543),(246,501),(265,493),(293,486),(334,481),(336,487),(330,491),(299,496),(292,518),(259,521),(237,547),(227,550)],dark=61)
Lbase1=part([(118,306),(139,299),(147,328),(127,336)])
Lbase2=part([(135,480),(155,489),(143,522),(123,518)])
R1=part([(665,431),(673,424),(719,441),(727,445),(724,457),(712,454),(675,440),(667,443)],dark=45)
R2=part([(651,450),(665,442),(698,481),(692,492),(685,488)],dark=46)
R3=part([(617,457),(619,452),(633,450),(637,439),(654,438),(669,424),(678,429),(672,440),(664,460),(653,456)],dark=45)
Rbase=part([(715,445),(727,444),(724,466),(710,479),(706,472)],dark=44)
R4=part([(663,587),(705,577),(719,568),(723,586),(711,595),(676,604)],dark=42)
R5=part([(651,580),(677,560),(690,571),(668,590)],dark=48)
R6=part([(620,561),(641,564),(657,573),(673,569),(683,590),(675,604),(663,598),(654,586),(644,584),(640,574),(621,571)],soft=1,dark=29)
Rsensor=part([(670,572),(687,569),(711,565),(720,574),(706,592),(682,593),(674,585)],dark=65)
def link(frame,cut,A,p,q,d,light=1):
    # Project each link between its two moving joint centers.
    v=np.subtract(q,p)
    a=np.rad2deg(np.arctan2(v[1],v[0]))
    b=np.rad2deg(np.arctan2(v[1]+d[1],v[0]+d[0]))
    stretch=np.linalg.norm(v+d)/np.linalg.norm(v)
    M=T(*p)@R(b)@np.diag([stretch,1.,1.])@R(-a)@T(-p[0],-p[1])
    stamp(frame,cut,A@M,light)
def jaws(pre,post,lpose,rpose):
    x,y,angle,scale,c=lpose
    # Guide pins move in an arc. The distal pads stay parallel.
    u=np.sin(c*np.pi)
    du=np.array([27*c+12*u,89*c])
    dl=np.array([12*c+11*u,-89*c])
    L=T(x,y)@R(angle,scale)@T(-315-19*c-11*u,-397)
    gain=1+.089*clip((1-scale)*2.5)
    stamp(pre,Lbase2,L,gain)
    link(pre,L4,L,(132,522),(229,542),dl,gain)
    link(pre,L5,L,(190,452),(256,506),dl,gain)
    stamp(pre,L6,L@T(*dl),gain)
    stamp(post,Lbase1,L,gain)
    link(post,L1,L,(120,293),(211,260),du,gain)
    stamp(post,L3,L@T(*du),gain)
    link(post,L2,L,(190,356),(239,290),du,gain)
    stamp(post,left,L,gain)
    x,y,angle,scale,c=rpose
    u=np.sin(c*np.pi)
    du=np.array([-17*c-6*u,56*c])
    dl=np.array([-17*c-6*u,-56*c])
    A=T(x,y)@R(angle,scale)@T(-630+17*c+6*u,-510)
    stamp(pre,Rbase,A)
    link(pre,R1,A,(721,449),(671,430),du)
    stamp(pre,R3,A@T(*du))
    link(pre,R2,A,(693,485),(659,449),du)
    link(post,R4,A,(717,580),(670,598),dl)
    link(post,R5,A,(684,567),(655,580),dl)
    stamp(post,R6,A@T(*dl))
    stamp(post,Rsensor,A)
    stamp(post,right,A)

def track(*keys):
    t,*vals=np.array(keys,dtype=float).T
    v=np.array(vals).T
    sl=np.diff(v,axis=0)/np.diff(t)[:,None]
    g=np.zeros_like(v)
    a,b=sl[:-1],sl[1:]
    g[1:-1]=np.where(a*b>0,2*a*b/(a+b+1e-16),0)
    def interp(i):
        j=np.clip(np.searchsorted(t,i)-1,0,len(t)-2)
        h=t[j+1]-t[j]
        u=clip((i-t[j])/h)
        return v[j]+(v[j+1]-v[j])*ease(u)+h*u*(1-u)*((1-u)*g[j]-u*g[j+1])
    return interp
ltrack=track((0,315,397,0,1,0),(17,359,418,4,.9,.04),(38,424,482,10,.728,.19),(51,466,510,9,.65,.39),(58,494,523,6,.623,.60),(64,506,528,4,.619,.97),(67,506,528,4,.62,1),(74,505,526,3,.62,1),(82,502,525,2,.626,1),(87,499,520,1,.63,1),(94,500,522,1.5,.626,1),(101,500,523,2,.625,.67),(109,468,507,1,.667,.27),(119,419,478,-3,.735,.21))
rtrack=track((0,630,510,0,1,0),(11,613,524,-3,.975,.15),(19,591,536,-5,.946,.5),(26,575,541,-5,.933,.79),(31,574,541,-5,.936,1),(35,574,549,-6,.94,1),(48,582,619,-12,.99,1),(56,588,646,-14,1.025,1),(64,588,647,-14,1.028,1),(70,590,648,-13.4,1.03,1),(75,599,652,-12,1.045,1),(81,606,665,-11,1.061,1),(86,611,659,-9,1.082,1),(92,666,588,-2,1.121,1),(102,745,450,7,1.15,1),(110,764,420,9,1.159,1),(119,756,433,7,1.155,1))
def composite(frame,layer):
    m=cv.cvtColor(layer[:,:,3],cv.COLOR_GRAY2BGR)
    return cv.add(layer[:,:,:3],cv.multiply(frame,255-m,scale=1/255))

# The paper is modelled in material coordinates. Feed 105 units of stock
# over the cylinder, then separate the surfaces at the perforated edge.
pu=.87
swing=track((86,0,0,0),(89,-12,.08,.18),(93,-44,.32,.48),(99,-83,.73,.79),(106,-115,1,.98),(112,-136,.91,1),(119,-120,.86,1))
grain=rng.normal(0,3.4,(358,151)).astype('f')
grain+=blur(rng.normal(0,7,grain.shape).astype('f'),1.7)
grain+=blur(rng.normal(0,11,grain.shape).astype('f'),4)
rag=rng.normal(0,.78,129)+np.sin(np.arange(129)*.39)*.56
def paper(i):
    # Vertices are sampled densely enough to cover even a near edge-on fold.
    lx,ly,la,ls,lc=ltrack(i)
    rx,ry,ra,rs,rc=rtrack(i)
    progress=ease((i-74)/12)
    release=ease((i-94)/10)
    pull=clip((ry-541)/105) if i<=56 else 1.
    advance=pull*105
    grip=ease((i-23)/8)
    clamp=ease((i-55)/9)*(1-release)
    settle=1-.72*ease((i-101)/18)
    free=ease((i-86)/10)
    lift=ease((i-68)/11)
    ax,ay=rtrack(min(86,i))[:2]
    bend,fold,hang=swing(i)
    def initial(u,h):
        t=ease(h/68)
        f=ease(h/(68+advance))
        s=ease((h-54)/117)
        x=493+u*102.6+(1.-10*u)*t+pull*((-6.+11*u)*ease(h/88)+(5+7*u)*s)
        y=480+h-1.1*np.sin(3.15*u)*f
        return x,y
    zx,zy=initial(pu,61+advance)
    # Simple area resampling of the projected surface. A continuous texture
    # and matching irregular boundaries are used on the two sides of the rip.
    def section(lower):
        start=68 if lower else 0
        end=173 if lower else 68+(advance if i<56 else 0)
        u,h=np.meshgrid(np.linspace(0,1,286,dtype='f'),np.linspace(start,end,int((end-start)*2.5)+1,dtype='f'))
        mat=h+105-advance
        x,y=initial(u,h)
        t=clip((h-68)/105)
        te=ease(h/66)
        tear=np.interp(u,np.linspace(0,1,len(rag)),rag).astype('f')
        diff=(u-pu)*104
        curl=(1-clip((h-68)/105))
        jag=tear*np.exp(-np.abs(mat-68)/6)
        y+=jag*ease((advance-40)/60)
        fx=ease((h-4)/(57+advance))
        x+=fx*(ax-zx)*grip
        y+=fx*(ay-zy)*grip
        # Light scalloping of the free end, narrowing at the pinch.
        edge=clip((mat-138)/35)**2
        waves=np.sin(9*u+mat*.034)+.41*np.sin(19*u-mat*.067)
        y+=edge*(1.8*waves+2.7*np.sin((u-pu)*4))*grip
        x+=te*(.41+pull*.69)*np.sin(h*.075+u*4+advance*.05)*grip
        x+=grip*(1.8*np.sin((mat-173)*.071)+.72*np.sin((mat-173)*.187))*ease((mat-105)/52)
        # Grip creases fan out towards the center of the paper.
        r=np.hypot(diff,mat-166)
        phi=np.arctan2(diff,166-mat+.1)
        ripples=(np.sin(12*phi+.023*r)+.43*np.cos(21*phi-.04*r))
        loc=grip*np.exp(-r/51)*ease((h-7)/30)
        x+=1.52*loc*ripples*ease(r/13)
        y+=1.6*loc*np.cos(13*phi)*clip(r/11)
        # displacements induced by the opposing grip
        ld=np.exp(-((h-48)/31)**2-(u/.46)**2)*te
        x+=ld*(clamp*(lx-506)-1.3*lc*np.sin(.28*h)*clamp)
        y+=ld*(clamp*(ly-528)+1.5*clamp*np.sin(u*24+h*.106))
        # split propagates from right to left. Relieve the upper piece
        # as the lower one is pulled taut and curves away.
        g=clip((progress+u-1)/.91)
        spread=(g**1.26)*.78+.22*ease(g*6)
        if lower:
            x+=spread*curl*(12+9*u)
            y+=spread*curl*(22+12*u)
            x+=5.2*lift*np.sin(t*np.pi)*(.4+u)
            y+=2.3*lift*np.sin(6*u)*np.sin(t*np.pi)
            # resolve into a diagonal along the suspended sheet and a
            # transverse coordinate across the soft folds
            phase=.196*(i-86)
            sx=(x-ax)*(1-free)+free*(diff*1.13+1.45*loc*ripples+1.6*np.sin(mat*.076))
            sy=(y-ay)*(1-free)+free*((mat-166)*1.135+jag+edge*2.34*waves+loc*np.cos(13*phi))
            along=-(sx+sy)*.70710678
            cross=(sx-sy)*.70710678
            an=.105*cross+.011*along+.54*phase+.63*np.sin(.045*along+phase)+phi*3
            cross=cross*(1-.28*hang)-fold*3.2*np.sin(an)*ease(r/32)
            along=along+fold*(4*np.sin(.078*cross+phase)+2.2*np.sin(an+.5))*ease(r/30)
            b=np.deg2rad(bend-45)+fold*.139*np.sin(phase-.018*along)
            x=rx+along*np.sin(b)+cross*np.cos(b)
            y=ry-along*np.cos(b)+cross*np.sin(b)
        else:
            recoil=ease((i-86)/5)
            x-=te*(spread*4+recoil*(4+4*u))
            y-=te*(spread*8+recoil*(1.2+2*u))
            y+=te*release*settle*(2.2*np.sin(7*u+.41*i)+1.6*np.sin(i*.5))
            x+=te*release*settle*(2.5*np.sin(.4*i+u*2))
        # diffuse lighting, micro-embossing and contact shadows
        stock=sample(grain,u*105+10,mat+110)
        embossed=np.sin(1.54*mat)*np.sin(1.55*diff)
        light=stock*.67+embossed*1.32
        base=249-43*ease((h-4)/60)+pull*17*te+11*ease((h-75)/92)
        base+=4.1*np.sin(3.7*u-.6)-3.7*u
        light+=pull*te*(3.6*waves+2.1*np.cos(h*.12+u*7))
        light+=loc*(15*ripples-23*np.exp(-r/15))
        light+=clamp*ld*(8*np.cos(.29*h-u*13)-16)
        light-=np.exp(-((mat-68)/.67)**2)*(8+8*np.cos(164*u))*ease((advance-69)/30)
        light-=12*(1-clip(np.abs(mat-68)/1.4))*progress
        if lower:
            light+=spread*curl*(7*np.sin(11*u+2.1*t)-6)
            light+=fold*(13*np.cos(an)+5*np.sin(2*an+r*.02)+6*np.sin(4*phi-.1*r)-6)
            light-=fold*10*ease(1-r/71)
            light+=free*9
        else:
            light+=te*progress*(4.1*np.sin(11*u-.6)-4)
        grey=np.minimum(base+light,251)
        white=ease(h/47)
        warm=5*(1-white)
        rgb=np.stack([grey+warm+2,grey-2.,grey-4+6*white],axis=2)
        # blend into original highlight on the roll
        old=sample(src,clip(u*.946+.024)*(102-8*ease(h/68))+493.5,np.minimum(544,480+h))
        same=(1-ease((h-2)/39))+(1-pull)*ease((h-2)/39)*(1-grip*ease((h-28)/36))
        rgb+=same[...,None]*(old-rgb)
        # rasterize in a local rectangle, with coverage antialiasing
        x0=int(x.min())-5
        y0=int(y.min())-5
        w=int(x.max())-x0+7
        hh=int(y.max())-y0+7
        idx=(np.int32((y-y0)*2)*w*2+np.int32((x-x0)*2)).ravel()
        def buffer(a=None):
            return np.bincount(idx,a,minlength=4*w*hh).astype('f').reshape(hh*2,w*2)
        wt=buffer()
        den=blur(wt,.95)
        # Woven fibers blur at camera resolution
        col=np.stack([blur(buffer(k.ravel()),.95)/np.maximum(den,.0001) for k in rgb.transpose(2,0,1)],axis=2)
        mask=ease((den-.026)/.64)
        if not lower:
            mask*=ease((np.arange(hh*2,dtype='f')*.5+y0-480)/5)[:,None]
        co=cv.resize(col*mask[...,None],(w,hh),interpolation=cv.INTER_AREA)
        alpha=cv.resize(mask,(w,hh),interpolation=cv.INTER_AREA)
        return x0,y0,blur(np.dstack([co,alpha*255]),.59)
    out=np.zeros((H,W,4),np.uint8)
    for lower in ([False,True] if i>=56 else [False]):
        x,y,v=section(lower)
        h,w=v.shape[:2]
        dst=out[y:y+h,x:x+w]
        dst[:]=u8(v+(1-v[:,:,3:]/255)*dst+.5)
    return out

def shade(layer,alpha,dx,dy,radius,strength,scale=4):
    # project a diffuse shadow onto the wall and nearby surfaces
    w,h=W//scale,H//scale
    m=cv.resize(alpha,(w,h),interpolation=cv.INTER_AREA)
    m=cv.warpAffine(m,T(dx/scale,dy/scale)[:2],(w,h))
    m=cv.resize(blur(m,radius/scale),(W,H))
    factor=cv.cvtColor(255-cv.convertScaleAbs(m,alpha=strength),cv.COLOR_GRAY2BGR)
    layer[:,:,:3]=cv.multiply(layer[:,:,:3],factor,scale=1/255)

def frame(i):
    if i==0:return src
    pre=np.zeros((H,W,4),np.uint8)
    post=pre.copy()
    jaws(pre,post,ltrack(i),rtrack(i))
    sheet=paper(i)
    base=bg.copy()
    mask=cv.max(pre[:,:,3],post[:,:,3])
    fade=ease(i/13)
    shade(base,mask,-7,20,20,.168*fade)
    shade(base,sheet[:,:,3],-4,13,11,.135*ease((i-32)/12))
    shade(sheet,post[:,:,3],-2,4,4,.24,2)
    shade(sheet,post[:,:,3],-3,8,9,.1)
    im=composite(composite(composite(base,pre),sheet),post)
    if i<5:
        im=cv.addWeighted(src,1-ease(i/3.8),im,ease(i/3.8),0)
    return im

def main():
    frames=[]
    for i in range(120):
        # Integrate the exposure during fast movements.
        if 3<i<31 or 33<i<64 or 73<i<117:
            center=frame(i)
            dt=.158 if i<87 else .132
            before,after=frame(i-dt),frame(i+dt)
            frames.append(cv.addWeighted(center,.4,cv.addWeighted(before,.5,after,.5,0),.6,0))
        else:
            frames.append(frame(i))
        if not i%12:print(i,flush=True)
    artifact_io.save(frames,root)

if __name__=='__main__':
    main()
