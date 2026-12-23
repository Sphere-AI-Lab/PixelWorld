"""One take, reconstructed from first_frame.png. Units in the jaw and bottle
models are in pixels at their respective initial depths."""
from pathlib import Path
import math
import numpy as np
import cv2
from PIL import Image
import artifact_io

case_dir=Path(__file__).resolve().parent
cv2.setNumThreads(2)
im=np.asarray(Image.open(case_dir/'first_frame.png').convert('RGB')).copy()
H,W=im.shape[:2]
rng=np.random.default_rng(1042)
F=np.float32
def A(x): return np.array(x,dtype=F)
def rot(a):
    c,s=math.cos(a),math.sin(a)
    return A([[c,-s],[s,c]])
def sat(t): return np.clip(t,0.,1.)
def ramp(t,a,b):
    q=sat((t-a)/(b-a))
    return q*q*(3-2*q)
def ease(t,a,b):
    q=sat((t-a)/(b-a))
    return q**3*(10+q*(6*q-15))
def blur(m,s): return cv2.GaussianBlur(m,(0,0),s) if s else m
def mask(shape,pts,s=0):
    out=np.zeros(shape[:2],np.uint8)
    cv2.fillPoly(out,[np.int32(np.round(A(pts)*16))],255,cv2.LINE_AA,4)
    return blur(out.astype(F)/255,s)
def blend(bg,fg,a):
    return bg+(fg-bg)*a[...,None]
def byte(m):return np.clip(m+.5,0,255).astype(np.uint8)
def sample(img,x,y):
    return cv2.remap(img,x.astype(F),y.astype(F),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def noise(shape):
    h,w=shape[:2]
    n=rng.normal(0,1,(h,w)).astype(F)
    for k,amt in [(3,1.15),(12,1.25),(31,1.60)]:
        n+=cv2.resize(rng.normal(0,amt,(max(1,h//k),max(1,w//k))).astype(F),(w,h),interpolation=cv2.INTER_CUBIC)
    return n

# Fit the table and the rim of the shallow tray behind the moving hand.
upper=[[120,355],[121,337],[128,332],[134,334],[156,359],[192,367],[196,372],[198,391],[236,399],[239,401],[238,414],[235,417],[169,410],[144,399],[133,383]]
lower=[[47,688],[82,648],[93,641],[135,628],[208,624],[210,626],[210,636],[207,638],[162,642],[143,669],[102,673],[63,706],[51,706]]
def clean_tray():
    y,x=np.indices((H,W),dtype=F)
    n=noise(x.shape)
    floor=A([125,124,127])+(n+.052*(y-355))[...,None]
    table=A([197,195,198])+(n-.04*(y-400))[...,None]
    shadow=mask(x.shape,[(78,649),(108,620),(201,625),(222,641),(226,689),(170,689),(158,695),(107,688)],11)
    table-=shadow[...,None]*40
    table-=21*mask(x.shape,[(148,641),(240,635),(229,717),(157,720)],10)[...,None]
    floor=blend(floor,A([31,31,37]),mask(x.shape,[(-8,352),(-8,341),(69,395),(67,405)],.85))
    rec=blend(floor,table,ramp(x+.289*(y-341),79,83))
    # Variable width rim in perspective
    left=126-.237*(y-345)
    lo=650-.048*(x-65)
    hi=338-.025*(x-125)
    d=x-left
    e=lo-y
    f=y-hi
    outer=mask(x.shape,[(122,357),(126,345),(133,340),(143,337),(270,334),(245,641),(76,650),(65,646),(59,640),(57,632),(58,618)],.85)
    tray=A([4,80,147])+(n*.75)[...,None]
    tray+=A([15,20,18])*np.exp(-((d-4)/4.8)**2)[...,None]
    tray+=A([29,33,32])*np.exp(-((f-3)/4.3)**2)[...,None]
    tray+=A([20,28,26])*np.exp(-((e-3)/6)**2)[...,None]
    tray+=A([12,22,27])*np.exp(-((f-27)/1.35)**2)[...,None]
    tray+=A([8,12,16])*np.exp(-((e-8)/1.35)**2)[...,None]
    tray-=A([5,9,10])*(ramp(d,8,15)*ramp(f,25,55))[...,None]
    light=ramp(d,32,65)*ramp(f,37,106)*ramp(e,9,35)
    tray+=light[...,None]*A([22,27,26])
    rec=blend(rec,tray,outer)
    delete=mask(x.shape,[(-5,341),(13,349),(128,329),(143,336),(159,356),(199,365),(203,389),(244,396),(242,422),(164,415),(157,409),(97,455),(80,461),(78,475),(84,490),(72,532),(61,554),(117,629),(130,624),(214,618),(216,642),(165,648),(147,674),(103,679),(54,716),(-5,699)],1)
    delete=np.maximum(delete,mask(x.shape,[(-5,316),(66,317),(69,415),(31,551),(78,651),(-4,703)],5))
    delete=blur(cv2.dilate(delete,np.ones((11,11),np.uint8)),3)
    delete=np.maximum(delete,ramp(x,166,124)*ramp(y,311,337))
    delete=np.maximum(delete,ramp(x,239,211)*ramp(y,535,610))
    delete=np.maximum(delete,ramp(x,265,226)*ramp(y,346,374)*ramp(y,464,412))
    plate=blend(im.astype(F),rec,delete)
    # The original wrist casts a broad penumbra over this corner.
    fix=mask(x.shape,[(95,488),(172,487),(235,514),(230,620),(136,625),(73,627)],13)
    plate+=A([7,14,17])*fix[...,None]
    return byte(plate)

boutline=[(310.5,593),(312,570),(315,559),(321,553),(329,552.5),(346,552),(354,551),(389,550),(395,549),(402,547.8),(467,547),(500,546),(527,546),(531,548),(534,556),(536.5,575),(536.5,598),(535,613),(532,619),(528,620),(497,621),(457,622),(413,624.5),(361,627.7),(350,628),(319,626),(314,623),(311,613)]
# Remove just the elevated bottle. Complete the two occluded cylinders by
# continuing their printed labels and the illumination around the curves.
def bin_floor():
    x0,y0=298,523
    sl=np.s_[523:666,298:558]
    src=im[sl].astype(F)
    y,x=np.indices(src.shape[:2],dtype=F)
    x+=x0;y+=y0
    n=noise(x.shape)*.74
    middle=A([1,46,80])+(A([1,15,23])*(np.cos((x-426)*.025)*.5+.5)[...,None])
    middle+=(n-.010*(y-594)**2)[...,None]
    middle*= (.58+.42*ramp(x,311,360)*ramp(x,549,506))[...,None]
    middle+=A([2,4,8])*np.exp(-((x-316)/4)**2)[...,None]
    # upper bottle
    end=579-.004*(x-430)
    u=y-end+64
    v=sample(im,332+(x-329)*.966,452+u*.978).astype(F)
    fade=ramp(u,27,51)
    # Continue the label down from its legible upper half.
    label=sample(im,x,533+(.6*(u-32))).astype(F)
    label=blend(sample(im,x,y).astype(F),label,ramp(u,28,34))
    v=blend(label,v,fade)
    v*=(1-.27*ramp(u,40,66))[...,None]
    above=ramp(x,328,334)*ramp(x,540,529)*ramp(65-u,-.7,1.4)
    middle=blend(middle,v,above)
    # near bottle
    start=613-.031*(x-430)
    q=y-start
    new=sample(im,x,631-.025*(x-430)+np.clip(14-q,0,12)*.5).astype(F)
    new*=(.68+.32*ramp(q,0,18))[...,None]
    near=ramp(q,-1,1)*ramp(x,331-.29*q,336-.29*q)*ramp(x,537+.27*q,532+.27*q)
    middle=blend(middle,new,blur(near,1.0))
    middle=blend(middle,sample(im,541+.08*(x-536),y).astype(F)*.83,ramp(x,534,542))
    region=mask(x.shape,A(boutline)-A([x0,y0]))
    take=blur(cv2.dilate(region,np.ones((7,7),np.uint8)),1.35)
    lwall=sample(im,304+(x-304)*.13,y).astype(F)
    shadow=1-.52*ramp(x,308,329)
    lwall*=shadow[...,None]
    middle=blend(middle,lwall,ramp(x,330,313))
    clean=blend(src,middle,take)
    clean=blend(clean,lwall,ramp(x,327,314)*ramp(y,524,553)*ramp(y,660,627))
    clean+=A([11,10,8])*(ramp(y,525,551)*ramp(y,659,621)*ramp(x,311,355)*ramp(x,549,517))[...,None]
    clean-=(np.exp(-((y-583)/6)**2)*ramp(x,318,351)*ramp(x,544,528))[...,None]*A([2,10,15])
    edge_fill=sample(im,324+.13*(x-325),y).astype(F)
    clean=blend(clean,edge_fill,ramp(x,330,323)*ramp(x,312,321)*ramp(y,523,532)*ramp(y,574,550))
    return sl,byte(clean)
plate=clean_tray()
sl,floor_patch=bin_floor()

# Hand coordinates. X is the approach direction, Y the jaw opening.
ori=.1300
def local(p):return (A(p)-A([201,517]))@rot(ori)
def unit(x):
    return x/np.linalg.norm(x)
def matrix(a,b):
    d=unit(b-a)
    return A([[d[0],-d[1]],[d[1],d[0]]])
def tr(a,b):return np.column_stack((a,b)).astype(F)
class Part:
    def __init__(self,x0,x1,y0,y1):
        self.p=A([x0,y0])
        self.Y,self.X=np.mgrid[y0:y1,x0:x1].astype(F)
        self.pix=np.zeros((*self.Y.shape,4),F)
    def paint(self,m,c):
        a=sat(m)
        self.pix*=1.-a[...,None]
        self.pix[:,:,:3]+=a[...,None]*A(c)
        self.pix[:,:,3]+=a
    def poly(self,points,c,s=.36):
        self.paint(mask(self.Y.shape,A(points)-self.p,s),c)
    def oval(self,x,y,w,h,c):
        r=np.sqrt(((self.X-x)/w)**2+((self.Y-y)/h)**2)
        self.paint(sat(.5+(1-r)*min(w,h)),c)
    def pin(self,x,y,r=5.3):
        self.oval(x,y,r+2,r+1,[15,22,27])
        self.oval(x,y,r,r*.88,[58,67,68])
        self.oval(x+.4,y-.9,.76*r,.58*r,[99,106,105])
        self.oval(x+.5,y-1.6,r*.38,r*.28,[153,155,154])
    def finish(self,amount=.8,s=.52):
        self.pix[:,:,:3]+=self.pix[:,:,3:]*(amount*noise(self.Y.shape))[...,None]
        self.pix=blur(self.pix,s)
        return self
    def draw(self,img,M,C):
        b=M@self.p+C
        h,w=self.pix.shape[:2]
        corners=A([[0,0],[w,0],[w,h],[0,h]])@M.T+b
        x,y=np.maximum(0,np.int32(corners.min(axis=0))-2)
        X,Y=np.minimum(img.shape[:2][::-1],np.int32(corners.max(axis=0))+3)
        if X<=x or Y<=y:return
        z=cv2.warpAffine(self.pix,tr(M,b-[x,y]),(int(X-x),int(Y-y)),flags=cv2.INTER_LINEAR)
        dest=img[y:Y,x:X]
        dest*=1-z[:,:,3:]
        dest+=z

def make_palm():
    p=Part(-437,-118,-158,186)
    x,y=p.X,p.Y
    p.poly([(-314,-95),(-230,-144),(-201,-143),(-186,-104),(-170,-68),(-163,101),(-217,155),(-246,163),(-309,122)],[15,21,27])
    p.poly([(-283,-104),(-219,-143),(-204,-143),(-188,-98),(-185,-69),(-235,-53)],[27,33,37])
    p.poly([(-206,70),(-177,113),(-224,169),(-245,169),(-266,135)],[26,33,37])
    p.poly([(-181,79),(-178,104),(-215,147),(-237,153),(-234,136)],[16,22,24])
    p.poly([(-415,-74),(-370,-98),(-279,-100),(-269,117),(-350,118),(-403,97)],[19,25,30])
    p.poly([(-403,-85),(-386,-90),(-367,-90),(-367,114),(-391,103)],[37,42,44])
    # Project the moulded housing and its printing from the stationary twin
    sx=798-(x+138)*.836-.027*y
    sy=318-(y-6)*.736-.065*(x+210)
    tex=sample(im,np.clip(sx,803,953),np.clip(sy,247,386)).astype(F)
    hull=[(-380,-83),(-355,-96),(-281,-100),(-246,-110),(-211,-103),(-175,-81),(-144,-48),(-135,-29),(-135,45),(-141,62),(-164,83),(-204,107),(-232,116),(-283,112),(-321,121),(-360,118),(-391,97)]
    p.poly(hull,[10,15,18])
    tex=blend(A([22,30,33]),tex,ramp(x,-377,-318)*ramp(y,-104,-73)*ramp(y,109,75)*ramp(x,-137,-152))
    p.poly(A(hull)+A([-4,-3]),tex+A([-1,0,2]))
    p.poly([(-140,-38),(-134,-31),(-134,34),(-141,55),(-143,42),(-142,-29)],[18,23,31])
    p.poly([(-136,-15),(-130,-12),(-131,28),(-136,31)],[26,30,40])
    return p.finish(.50,.48)
palm=make_palm()
stud=Part(-12,13,-12,13)
stud.oval(0,0,9,9,[27,33,36])
stud.pin(0,0)
stud.finish(.6,.68)

# Parallel linkages, each machined from a pair of rails
def make_link(inner,side):
    p=Part(-22,144,-29,29)
    x,y=p.X,p.Y
    w=13 if inner else 15
    p.poly([(-5,-w),(119,-w),(128,-9),(129,8),(122,w),(8,w+6),(-5,w+3)], [14,22,26])
    p.poly([(10,w),(100,w-3),(109,w),(21,w+4)],[41,48,51])
    p.poly([(-5,-w),(118,-w),(123,-w+5),(122,w-6),(-5,w-4)], A([23,32,35])+(.14*y+2*x/120)[...,None])
    p.poly([(3,-w),(104,-w),(107,-w+2),(-2,-w+2)], [34,39,44])
    if not inner:
        p.poly([(16,7),(94,6),(105,10),(24,11)],[14,21,24])
    else:
        p.poly([(30,-12),(110,-14),(110,10),(33,15),(25,9)],[25,34,38])
        p.pin(61,0,4.6)
    p.oval(0,0,14,15,[22,28,32])
    p.oval(119.6,0,13,w,[27,33,40])
    p.pin(0,0)
    return p.finish(.78)
links=[[make_link(j,k) for j in (0,1)] for k in (-1,1)]

def make_finger(k):
    p=Part(-151,33,-189,226)
    x,y=p.X,p.Y
    X=201+math.cos(ori)*x-math.sin(ori)*y
    Y=517+math.sin(ori)*x+math.cos(ori)*y
    tex=sample(im,X,Y).astype(F)
    tex=blend(tex,A([26,39,49]),ramp(tex.max(axis=2),57,94))
    pts=upper if k<0 else lower
    p.poly(local(pts),tex)
    if k<0:
        p.poly([(-104,-168),(-93,-175),(-63,-147),(-43,-140),(-54,-120),(-71,-123)], [27,36,42])
        p.poly([(22,-120),(23,-106),(-33,-106),(-51,-110),(-26,-109),(16,-110)],[17,31,42])
        p.oval(-95,-164,10,10,[29,35,41])
        p.pin(-95,-164)
        p.pin(-66,-130,4.8)
    else:
        p.poly([(-123,189),(-94,150),(-78,143),(-44,143),(-102,195),(-115,201)],[27,36,41])
        p.poly([(-35,117),(-26,113),(18,103),(22,105),(0,111),(-25,119)],[16,30,39])
        p.oval(-121,197,11,13,[23,31,35])
        p.pin(-121,197,6.1)
        p.pin(-81,145,5.2)
    return p.finish(.42,.49)
fingers=[make_finger(k) for k in (-1,1)]
def make_wrist():
    p=Part(-612,-274,-147,251)
    x,y=p.X,p.Y
    # Black coupling ring, a satin alloy wrist casting and an inset fastener
    p.poly([(-504,-74),(-404,-103),(-371,-96),(-358,-77),(-346,-53),(-345,89),(-367,124),(-466,142)],[17,23,29])
    for xx in [-395,-384,-374]:
        p.poly([(xx,-92),(xx+3,-90),(xx+13,111),(xx+10,113)],[36,41,45])
    p.poly([(-581,-47),(-430,-86),(-392,-68),(-336,24),(-318,134),(-425,199),(-575,135)],[58,60,66])
    p.poly([(-546,-52),(-436,-83),(-404,-69),(-342,23),(-307,114),(-460,166)],A([85,82,86])+(.11*y-.08*(x+336))[...,None])
    p.poly([(-563,-28),(-421,-49),(-354,48),(-328,121),(-504,130)],A([76,74,80])+(.09*y-.045*(x+340))[...,None])
    p.oval(-381,54,20,24,[89,87,91])
    p.oval(-381,54,17,21,[38,36,41])
    p.oval(-378,55,12,16,[24,25,30])
    p.oval(-375,56,7,10,[41,40,45])
    p.poly([(-603,63),(-477,6),(-312,90),(-292,176),(-433,240),(-599,178)],[137,138,145])
    p.poly([(-604,57),(-472,-1),(-315,86),(-451,151)],A([154,155,162])+(.10*y)[...,None])
    p.poly([(-451,148),(-315,86),(-289,175),(-431,242)],A([172,174,180])+(.088*(x+340)+.097*(y-135))[...,None])
    p.poly([(-451,149),(-316,86),(-315,90),(-453,153)],[191,190,193])
    p.poly([(-604,57),(-451,148),(-431,242),(-601,166)],A([134,137,143])+(.06*y)[...,None])
    return p.finish(.96,.81)
wrist=make_wrist()

def make_arm():
    p=Part(-685,70,-147,139)
    x,y=p.X,p.Y
    p.poly([(-669,-114),(-150,-97),(0,-96),(47,-43),(53,57),(-22,96),(-672,110)],A([116,119,127])-(.23*y)[...,None])
    p.poly([(-669,-114),(-33,-98),(-25,18),(-671,26)],A([165,167,173])-(.15*y)[...,None])
    p.poly([(-666,22),(-24,16),(-24,21),(-667,29)],[182,182,188])
    return p.finish(1,.75)
arm=make_arm()

def hand(G,B,close,t):
    # The two closed four-bars share a drive. The palm moves back a few
    # millimetres as the links straighten, so the distal pads stay in place.
    z=np.zeros((H,656,4),F)
    s=35.1-close
    dx=math.sqrt(114.4**2+35.1**2-s*s)
    base=G+B@A([114.4-dx,0])
    hinge=base+B@A([-472,93])
    axis=matrix(A([-515,885]),hinge)
    arm.draw(z,axis*np.linalg.norm(B[:,1]),hinge)
    for i,k in enumerate((-1,1)):
        distal=A([-95,-164]) if i==0 else A([-121,197])
        other=A([-66,-130]) if i==0 else A([-81,145])
        d=A([dx,k*s])
        # Project the slight twist of the contact plates as the jaws close.
        roll=(.043 if k<0 else .168)*ramp(close,8,64)
        M=rot(roll)
        pivot=A([0,k*109])

        D=G+B@A([0,-k*close])
        for j,pos in enumerate([distal,other]):
            # The second bell crank is pinned inside the housing
            if j:
                vy=k*(81.-close)
                d=A([math.sqrt(119.65**2-vy**2),vy])
            pos=pivot+M@(pos-pivot)
            links[i][j].draw(z,B@matrix(A([0,0]),d),D+B@(pos-d))
        fingers[i].draw(z,B@M,D+B@(pivot-M@pivot))
    palm.draw(z,B,base)
    wrist.draw(z,B,base)
    for k,pos in enumerate([[-209.4,-128.9],[-235.4,161.9]]):
        stud.draw(z,B,base+B@A(pos))
    return z

# Texture coordinates of the cylindrical container in the supplied view
origin=A([423.8,587.])
theta0=-.026
R=38.35
edge=mask(im.shape,boutline,.58)
def bottle(c,ang,scale,turn,lift,drop):
    # Orthogonal cylinder coordinates in the camera's image plane. At the
    # end of the turn one sees a portion of the circular lid at the near end.
    a,b=np.maximum([0,0],np.int32(c)-164)
    i,j=np.minimum([656,H],np.int32(c)+165)
    yy,xx=np.mgrid[b:j,a:i].astype(F)
    C,S=math.cos(ang),math.sin(ang)
    u=((xx-c[0])*C+(yy-c[1])*S)/scale
    v=((yy-c[1])*C-(xx-c[0])*S)/scale
    persp=1+.00039*turn*u
    u*=persp;v*=persp
    q=-.229*turn
    l=math.sqrt(1-q*q)
    z=np.sqrt(np.maximum(R**2-v*v,0))
    X=(u+q*z)/l
    # Shift the visible part of the printed sleeve as the viewing azimuth changes.
    phi=np.arcsin(np.clip(v/R,-1,1))
    tilt=.305*turn+.041*lift
    v0=np.where(abs(v)<R, R*np.sin(np.clip(phi+tilt,-1.571,1.571)),v)
    # Intersect the line of sight with the plane of the near endcap
    end=-109.
    capdepth=(u-end*l)/max(.0001,-q)
    seam=(end*l-u-q*z)
    cap=ramp(seam,-.6,.8)*ramp(turn,0,.26)
    X0=np.maximum(X,-109.-.065*z)
    X0=X0*(1-cap)+cap*(-106+.02*v)
    clipAmt=ramp(turn+lift*.15,0,.36)
    X0=X0+clipAmt*(np.clip(X0,-106+3*(v0/R)**6,105.-3*(v0/R)**6)-X0)
    v0=v0+clipAmt*(np.clip(v0,-35.7,34.6)-v0)
    uf=X0*math.cos(theta0)-v0*math.sin(theta0)+origin[0]
    vf=v0*math.cos(theta0)+X0*math.sin(theta0)+origin[1]
    tex=sample(im,uf,vf).astype(F)
    # Turn the approaching end into the visible elliptical lid.
    # Inside the barrel the near silhouette is at the far lip of that lid.
    side=R-abs(v)-1.25*ramp(-X,71,85)
    radius=np.sqrt(np.maximum((R-1.1)**2-v*v,0))
    start=u-end*l-q*radius
    finish=106.5*l+(.093+.139*turn)*z-u
    farR=5.5
    rounded=np.sqrt(np.maximum(farR-side,0)**2+np.maximum(farR-finish,0)**2)
    analytic=ramp(start,-1.3,1.1)*ramp(farR-rounded,-1.1,1.4)
    ch=sample(edge,(u*math.cos(theta0)-v*math.sin(theta0))+origin[0],
              v*math.cos(theta0)+u*math.sin(theta0)+origin[1])
    opacity=ch+(analytic-ch)*ramp(turn+.3*lift,0,.78)
    height=lift*(1-drop)
    # recover some light on the part that rotated out of shadow
    gloss=np.exp(-((v+14.-turn*10+3*height)/10)**2)
    tex+=((turn*(9.+14.*(v/R)) + height*8. + (turn*7+height*5)*gloss))[...,None]
    tex+=A([-13,-3,7])*(drop*sat((v+15)/55))[...,None]
    tex-=A([9,5,2])*(turn*ramp(v,13,39))[...,None]
    # The high-contrast highlight on the shallow polished collar moves with incidence.
    strip=np.exp(-((v+18-11*turn+3*height)/1.23)**2)*ramp(X,-100,-92)*ramp(X,-70,-76)
    tex+=A([25,23,20])*(strip*turn)[...,None]
    tex-=A([34,29,24])*(turn*(abs(v)/R)**4)[...,None]
    tex-=A([17,14,13])*ramp(X,101,110)[...,None]*turn
    dc=A([107,88,90])+(.47*capdepth-.26*v)[...,None]
    ring=np.sqrt(v*v+capdepth*capdepth)
    dc+=A([18,16,14])*np.exp(-((ring-31)/2.36)**2)[...,None]
    dc+=A([9,9,9])*np.exp(-((ring-27)/1.8)**2)[...,None]
    dc-=A([9,9,10])*np.exp(-((ring-24)/3.)**2)[...,None]
    dc+=A([17,17,15])*np.exp(-((ring-35)/1.5)**2)[...,None]
    dc-=A([15,12,11])*ramp(ring,34,39)[...,None]
    tex=blend(tex,dc,cap)
    tex+=A([1.,1.,1.])*(turn*(np.sin(X*2+v)*np.cos(.3*v+X*.18)*2.5))[...,None]
    obj=np.zeros((H,656,4),F)
    obj[b:j,a:i,:3]=sat(opacity)[...,None]*tex
    obj[b:j,a:i,3]=sat(opacity)
    if turn>0:
        roi=obj[b:j,a:i]
        roi+=ramp(turn,0,.4)*(blur(roi,.72)-roi)
    return obj

def pose(t):
    glide=ease(t,1,31)
    lower=ramp(t,18,35)
    clamp=ramp(t,34,43)
    lift=ease(t,44,63)
    carry=ease(t,53,85)
    turn=ease(t,55,86)
    down=ease(t,78,95)
    openjaw=ramp(t,95,103)
    leave=ease(t,101,121)
    up=ramp(t,102,114)
    sz=1+.184*lift-.046*carry-.237*down
    ang=theta0-1.386*turn
    # Raise almost vertically, clear the rim, then swing and align lengthwise.
    c=origin+A([-10,-58])*lift+A([-286,-98])*carry+A([36,59])*down
    grip=c+rot(ang)@A([-24*sz,0])
    aim=ang+(ori-theta0)*(1-glide)+.855*leave
    G=grip+A([-199,-71])*(1-glide)+A([-9,-37])*(glide-lower)
    G+=A([-113,58])*leave+A([-21,-15])*up
    scale=.835*sz+.165*(1-lower)+.199*up
    closing=27*glide+16*lower+23*clamp-29*openjaw-25*up
    # foreshortening of the oblique tool as it descends and turns
    squeeze=1-.13*glide-.063*lower+.078*lift+.022*turn+.044*up
    shear=-.066*glide+.071*turn
    B=rot(aim)@A([[squeeze,.012*glide],[shear,1.]])*scale
    return G,B,closing,c,ang,sz,turn,lift,down

def shade(alpha,sigma,offset,shrink=4):
    # Work on a reduced grid for a broad area light penumbra.
    w,h=alpha.shape[::-1]
    a=cv2.resize(alpha,(w//shrink,h//shrink),interpolation=cv2.INTER_AREA)
    a=blur(a,sigma/shrink)
    a=cv2.warpAffine(a,A([[1,0,offset[0]/shrink],[0,1,offset[1]/shrink]]),a.shape[::-1])
    return cv2.resize(a,(w,h))

grain=noise((H,656))*.44
def render(t):
    G,B,close,c,ang,sz,turn,lift,down=pose(t)
    arm=hand(G,B,close,t)
    far=1-ramp(t,18,36)+lift-down+ramp(t,101,116)
    img=plate[:,:656].astype(F)
    if t>44:
        img[sl]=floor_patch
        obj=bottle(c,ang,sz,turn,lift,down)
        alt=lift-down
        sh=shade(obj[:,:,3],6+14*alt,(8+12*alt,10+24*alt))
        contact=shade(obj[:,:,3],4+5*alt,(4,5),2)
        img*=(1-(.315-.105*alt)*sh-.275*(1-alt)*contact)[...,None]
        img=img*(1-obj[:,:,3:])+obj[:,:,:3]
        if t<48:img=blend(plate[:,:656].astype(F),img,np.asarray(ramp(t,44,48)))
    longsh=shade(arm[:,:,3],23+13*far,(18,43+far*13))
    soft=shade(arm[:,:,3],8+7*far,(7+8*far,10+15*far))
    contact=shade(arm[:,:,3],3,(2,4),2)
    field=.208*longsh+(.134-.057*far)*soft+.18*(1-far)**2*contact
    img*=1-field[...,None]*A([1.08,.98,.88])
    # Slight depth of field and opening of the shutter.
    dt=.27
    before=pose(max(0,t-dt));after=pose(t+dt)
    mid=A([-110,0])
    d=after[0]-before[0]+(after[1]-before[1])@mid
    length=np.linalg.norm(d)
    if length>1.55:
        r=unit(d)*min(2.6,length*.32)
        tr1=tr(np.eye(2),r)
        tr2=tr(np.eye(2),-r)
        arm=.52*arm+.24*(cv2.warpAffine(arm,tr1,(656,H))+cv2.warpAffine(arm,tr2,(656,H)))
    arm=blur(arm,.49)
    arm[:,:,:3]*=1+.057*lift-.04*down
    arm[:,:,:3]+=arm[:,:,3:]*grain[...,None]
    img=img*(1-arm[:,:,3:])+arm[:,:,:3]
    final=im.copy()
    final[:,:656]=byte(img)
    return final

if __name__=='__main__':
    frames=[im]
    for frame in range(1,120):
        rgb=render(frame)
        if frame<8:
            # Align the photographic first pose with the moving joints during
            # the short acceleration from rest.
            G,B,close=pose(frame)[:3]
            g0,b0=pose(0)[:2]
            M=B@np.linalg.inv(b0)
            guide=cv2.warpAffine(im[:,:270],tr(M,G-M@g0),(270,H),borderMode=cv2.BORDER_REPLICATE)
            w=ramp(frame,0,8)
            rgb[:,:270]=cv2.addWeighted(guide,1-w,rgb[:,:270],w,0)
        frames.append(rgb)
    artifact_io.save(frames,case_dir)

    # Additional lossless video file for direct playback.
    import shutil, subprocess
    if shutil.which('ffmpeg'):
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-framerate','24',
                        '-i',str(case_dir/'frames'/'%02d.png'),'-frames:v','120','-an',
                        '-c:v','libx264rgb','-crf','0','-preset','fast','-threads','3',
                        '-movflags','+faststart',str(case_dir/'video.mp4')],check=True)
