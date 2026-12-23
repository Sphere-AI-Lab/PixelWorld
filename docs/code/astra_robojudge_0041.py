"""Bimanual pick and place. All image textures are taken from the input photograph."""
import numpy as np
import cv2
from pathlib import Path
from PIL import Image
import artifact_io
cv2.setNumThreads(3)
root=Path(__file__).resolve().parent
src=np.array(Image.open(root/'first_frame.png').convert('RGB'))
H,W=src.shape[:2]
Y,X=np.indices((H,W),dtype='f')
def clip(x):return np.clip(x,0,1)
def smooth(x):
    x=clip(x)
    return x*x*(3-2*x)
def s(a,b,x):return smooth((x-a)/(b-a))
def mix(a,b,m):return a+(b-a)*m
def blend(a,b,m):return mix(a,b,m[...,None])
def gauss(a,r):return cv2.GaussianBlur(a,(0,0),r)
def u8(a):return np.clip(a+.5,0,255).astype('uint8')
def poly(points):
    p=np.array(points).reshape(-1,2)
    x0,y0=np.maximum(p.min(axis=0).astype(int)-3,0)
    x1,y1=np.minimum(p.max(axis=0).astype(int)+4,[W,H])
    dst=np.zeros((H,W),'f')
    sub=np.zeros(((y1-y0)*4,(x1-x0)*4),'uint8')
    cv2.fillPoly(sub,[np.int32(np.round((p-[x0,y0])*4+1.5))],255)
    dst[y0:y1,x0:x1]=cv2.resize(sub,(x1-x0,y1-y0),interpolation=cv2.INTER_AREA)/255.
    return dst
def dil(a,r):return cv2.dilate(a,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(r*2+1,r*2+1)))
def er(a,r):return -dil(-a,r)
def remap(a,x,y):return cv2.remap(a,x.astype('f'),y.astype('f'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
def rot(deg):
    c,sn=np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))
    return np.array([[c,-sn],[sn,c]])
def vec(*p):return np.array(p,dtype=float)
def pose(p,q,ang=0,scale=1):
    A=rot(ang)*scale
    return np.vstack((np.column_stack((A,q-A@p)),[0,0,1]))
def point(M,p):return M[:2,:2]@p+M[:2,2]
def turn(p,a):return pose(p,p,a)

fruit=poly([458,431,465,428,480,424,489,423,503,425,513,425,521,420,532,417,540,413,561,413,579,414,589,416,591,414,595,418,607,426,613,429,618,437,619,445,616,454,615,465,611,469,603,477,599,481,590,484,580,488,570,493,564,497,556,499,547,499,544,497,553,497,560,494,562,492,548,489,528,479,525,474,515,471,503,466,499,461,501,457,506,458,500,454,495,447,477,442,465,437])
la=poly([114,740,120,719,130,691,143,655,144,653,149,640,155,627,160,621,165,617,172,615,186,617,191,608,183,604,180,600,181,594,184,590,192,589,199,577,236,580,248,592,247,593,254,596,259,601,260,608,255,618,247,627,248,651,254,655,257,662,256,668,245,704,239,707,225,740])
la*=1-poly([241,606,242,600,244,599,251,600,252,603,246,614,245,609])
la*=1-poly([194,618,197,612,204,615,200,622])
la*=1-poly([207,624,210,621,214,622,214,626])
ra=poly([889,739,875,695,855,662,849,662,841,657,824,620,825,611,831,608,830,579,823,572,810,567,800,568,795,567,794,560,796,555,801,555,820,561,837,561,833,553,826,550,828,532,869,524,886,538,893,541,895,547,887,555,893,568,903,566,911,567,921,572,929,580,938,599,946,614,946,618,955,638,970,679,971,688,970,698,982,696,991,707,996,727,991,739])
for hole in [[824,566,831,566,830,570],[861,579,874,571,878,578,865,583],[877,569,884,563,890,570,881,575]]:
    ra*=1-poly(hole)
lp=poly([199,579,198,564,195,548,196,535,203,515,209,492,215,481,221,475,230,473,244,471,257,478,270,490,275,504,275,516,277,520,274,532,271,548,265,571,262,580,254,586,245,591,242,598,225,603,198,593])
rp=poly([796,467,796,456,803,441,816,428,832,422,846,427,857,446,868,469,876,498,877,520,879,533,877,540,832,549,823,544,813,534,808,521,800,492,795,476])
lt=poly([164,471,165,465,168,461,172,459.5,179,460,186,464,201,480,201,483,205,484,211,491,221,503,229,514,234,531,233,543,229,551,222,556,214,557,202,550,189,531,176,516,173,493])
rt=poly([821,430,824,425,831,420,840,419,845,422,854,440,865,459,873,479,876,493,876,511,874,515,865,514,859,511,850,510,839,511,831,506,824,484,820,465,819,444])
lf=[
[231,475,238,459,247,435,257,418,265,407,268,405.5,273,406.5,274,409,273,416,266,430,264,439,260,447,256,460,250,469,244,475,235,478],
[243,473,258,445,265,434,276,414,279,412,283,412,285,416,283,426,276,438,273,448,270,457,263,473,255,486,247,484],
[254,484,267,458,277,442,284,432,289,432,292,435,291,442,284,455,282,465,277,478,270,491,263,499],
[264,495,277,472,285,458,291,452,295,452,299,455,298,461,292,470,290,480,285,495,280,512,273,516,267,511]]
rf=[
[829,424,822,410,815,393,803,374,794,361,790,359.8,786,361,785,365,788,374,795,384,798,393,804,409,812,422,820,429],
[816,427,803,404,796,388,778,368,774,368,771.5,370,772,377,779,389,784,401,790,413,799,431,805,438],
[806,436,797,413,783,391,779,389,775,390,774,394,775,400,782,413,785,424,793,440,801,451],
[798,447,788,424,780,410,775,407.5,770,410,770,416,778,427,780,439,788,457,793,469,800,470,805,460]]
lf=[poly(p) for p in lf]
rf=[poly(p) for p in rf]
left=np.maximum.reduce([la,lp,lt]+lf)
right=np.maximum.reduce([ra,rp,rt]+rf)
# Recover the table under each moving part. The long lines of wood bend near
# the edges of the lens. Sample strips of grain in straightened coordinates.
def table():
    orig=src.astype('f')
    dx=X-505
    v=Y+.042*dx+np.maximum(Y-385,0)/340*(.00031*dx**2+8.2e-10*dx**4)
    grain=orig-gauss(orig,7)
    pattern=np.zeros_like(orig)
    for ix,(lo,hi,x0,xf) in enumerate([(95,406,350,1),(407,671,242,1),(690,1024,714,-1)]):
        box=np.s_[331:720,lo:hi]
        y=v[box];x=X[box]
        rng=np.random.default_rng(58+ix)
        # quilt donor strips with a short feather at each join
        cur=325.
        while cur<835:
            stretch=.94+.0019*(cur-340)
            sign=rng.choice([-1,1])
            xx=x0+rng.uniform(-12,28)+(x-lo)*xf*(.96 if ix==1 else .82)/stretch
            yy=(363 if sign==1 else 360)+sign*((y-cur)/stretch-27)-.036*(xx-483)
            g=remap(grain,xx,yy)
            pattern[box]=blend(pattern[box],g,s(cur-4,cur+3,y))
            cur+=54*stretch
    # The broad color changes are much slower than the grain.
    def ramp(keys):
        return np.interp(Y,[q[0] for q in keys],[q[1] for q in keys]).astype('f')
    br=mix(ramp([(330,157),(445,157),(565,164),(635,170),(720,182)]),
           ramp([(330,153),(460,156),(570,154),(720,146)]),clip((X-134)/216))
    br=np.where(X>420,148.5-.046*(X-450)-.032*(Y-423),br)
    br=np.where(X>700,131-.04*(X-754)+.016*(Y-460)+s(500,620,Y)*4,br)
    br-=s(525,690,Y)*s(970,740,X)*s(730,800,X)*9
    hue1=np.array([16.,1.,-17.],dtype='f')
    hue2=np.array([16.,-1.,-15.],dtype='f')
    col=br[...,None]+blend(hue1,hue2,s(430,690,Y)*s(480,220,X))
    obj=np.maximum.reduce([left,right,fruit])
    arm=dil(obj,4)
    hard=gauss(arm,1.35)
    # Include the penumbra in the background repair.
    shadow=poly([181,722,208,573,284,477,329,446,339,480,318,580,311,722])
    sh=poly([728,409,755,416,865,466,910,720,762,720,756,553])
    shadow=np.maximum(shadow,sh)
    shadow=np.maximum(shadow,poly([466,438,559,414,612,428,620,472,585,498,547,506,518,485]))
    noise=np.random.default_rng(74).normal(0,2.15,Y.shape).astype('f')
    # restore fine fibers lost in perspective resampling
    detail=orig-gauss(orig,1.16)
    coord=X-.263*(Y-400)
    q=remap(detail,360+np.abs((coord%580)-290),345+np.abs((v%96)-48))
    newgrain=pattern*1.12+noise[...,None]+.84*q
    # Broad, irregular feather around the occluded region
    mask=clip(np.maximum(gauss(dil(obj,9),6)*1.52,
                         gauss(dil(shadow,18),10)*1.61))
    mask*=1-s(510,521,Y)*s(389,452,X)*s(726,680,X)
    mask*=s(885+(Y-380)*.44,876+(Y-380)*.44,X)
    mask*=s(170-.32*(Y-399),180-.32*(Y-399),X)
    mask=np.maximum(mask,hard)
    fill=col+newgrain
    clean=blend(orig,fill,mask)
    # Front bevel of the tabletop, behind the right wrist.
    edge=667+.564*(1022-X)-Y
    under=blend(np.array([3.,2.,4.]),np.array([26.,21.,22.]),s(-5,3,edge))
    clean=blend(clean,under,s(1,-1,edge)*mask*s(895,930,X))
    return clean.astype('f')
# Image-space rigid bodies. Each part has its own hinge and a premultiplied
# color map so the original background doesn't show through at the edges.
class Part:
    def __init__(self,im,alpha,origin=(0,0),soft=.48):
        x,y,w,h=cv2.boundingRect((alpha>.001).astype('uint8'))
        x=max(0,x-3);y=max(0,y-3)
        sl=np.s_[y:y+h+6,x:x+w+6]
        self.offset=vec(x,y)+origin
        a=gauss(alpha[sl].astype('f'),soft) if soft else alpha[sl]
        self.tex=np.dstack((im[sl]*a[:,:,None],a)).astype('f')
    def draw(self,dst,M,light=1.):
        h,w=self.tex.shape[:2]
        t=M[:2].copy()
        t[:,2]=point(M,self.offset)
        b=np.array([[0,0],[w,0],[w,h],[0,h]])@t[:,:2].T+t[:,2]
        x,y=np.maximum(0,np.floor(b.min(0)-2).astype(int))
        x1,y1=np.minimum([W,H],np.ceil(b.max(0)+2).astype(int))
        if x1<=x or y1<=y:return
        t[:,2]-=(x,y)
        a=cv2.warpAffine(self.tex,t,(x1-x,y1-y),flags=cv2.INTER_LINEAR)
        back=dst[y:y1,x:x1]
        back*=1-a[:,:,3:]
        if light!=1.: a[:,:,:3]*=light
        back+=a

def forearm(i,mask,texture):
    # Continue the curved outer shell as far as the flange, then the black
    # coupler and the next joint. u across the link and v along its length.
    v,u=np.indices((490,180),dtype='f')
    u-=90;v-=45
    basis=pose(vec(0,0),wrists[i],starts[i])
    xx=basis[0,0]*u+basis[0,1]*v+basis[0,2]
    yy=basis[1,0]*u+basis[1,1]*v+basis[1,2]
    sign=1-2*i
    a=u*sign
    def profile(vals):
        x,y=zip(*vals)
        return np.interp(a,x,y).astype('f')
    g=profile([(-57,35),(-54,60),(-51,104),(-48,137),(-42,156),(-24,161),(-10,150),(-6,164),(-2,236),(0,246),(3,215),(5,57),(7,18),(12,10),(35,13),(49,10),(55,24)]) if not i else profile([(-55,36),(-52,59),(-50,90),(-43,89),(-31,96),(-14,101),(0,100),(6,122),(11,209),(14,205),(17,49),(20,17),(37,10),(52,14),(58,27)])
    # Rounded cap
    cap=v+.0068*(a-1)**2+.07*a
    wall=52.8+.011*(v-118)-abs(a-(3 if i else -1))
    edge=np.minimum(195-cap,wall)-np.maximum(0,cap-179)**2*.033
    g*=1-.17*s(124,193,v)-.43*s(0,-4,edge)+.12*np.exp(-((edge-2)/1.1)**2)
    g*=1-.28*s(187,195,cap)
    g*=1-.6*np.exp(-((cap-190)/.95)**2)
    outer=g[:,:,None]*(vec(.988,.99,1.058) if not i else vec(.94,1.01,1.025))
    # ribbed collar with axial reflections and circumferential bevels
    z=v+.004*(a-4)**2
    g=profile([(-51,31),(-44,45),(-38,20),(-31,14),(-24,12),(-19,21),(-9,25),(-4,40),(0,80),(3,35),(7,18),(12,25),(22,12),(32,14),(38,29),(40,46),(44,14)])
    g*=.66+.4*s(193,205,z)
    radius=39+5*s(193,191,z)+4*s(212,214,z)+4*s(232,235,z)
    for k in [201,213,219,235]:
        g=g*(1-.62*np.exp(-((z-k)/1.7)**2))+np.exp(-((z-k-2)/1.1)**2)*(15+g*.5)
    joint=g[:,:,None]*vec(.85,.96,1.14)
    # metallic elbow cover
    e=v-249-.005*(a+4)**2
    elbow=np.minimum(e,61-abs(a+1)-.04*np.maximum(0,18-e)**2)
    b=profile([(-61,27),(-57,77),(-51,107),(-40,134),(-22,153),(-10,176),(-4,222),(1,152),(6,59),(10,25),(40,25),(55,18),(61,10)])
    b=b*(.86+.11*s(5,26,e))*(.52+.48*s(0,5,elbow))
    b+=np.exp(-((elbow-3)/1.8)**2)*44
    b*=1-.7*np.exp(-((a-7)/1.3)**2)
    for au in [-40,32]:
        dd=np.hypot(a-au,e-17)
        b=mix(b,8+8*s(1,3,dd)+90*np.exp(-((dd-4)/.8)**2),s(5,4,dd))
    joint=blend(joint,b[:,:,None]*vec(.94,1,1.05),s(-.7,.7,elbow))
    extension=blend(joint,outer,s(-.5,.5,edge))
    extension+=np.random.default_rng(8+i).normal(size=v.shape)[:,:,None]*(1.25+.015*extension)
    extalpha=s(-.75,.75,np.maximum.reduce([edge,radius-abs(a),elbow]))
    use=s(714,720,yy)
    if i: use=np.maximum(use,s(154,175,v))
    orig=remap(texture,xx,np.minimum(yy,719))
    alpha=mix(remap(mask,xx,np.minimum(yy,719)),extalpha,use)
    return Part(blend(orig,gauss(extension,.5),use),alpha,(-90,-45),.32),basis

wrists=[vec(218,606),vec(860,551)]
starts=[20,-23]
pads=[vec(276,512),vec(796,462)]
pivots=[vec(218,540),vec(850,496)]
knuckles=[[(241,468),(252,473),(262,485),(273,500)],[(820,419),(807,427),(799,438),(793,453)]]
hinges=[[(256,439),(267,446),(276,461),(283,475)],[(805,392),(793,400),(787,412),(781,427)]]
class Robot:
    def __init__(self,i):
        self.i=i
        arm,palm,thumb,fingers,whole=[(la,lp,lt,lf,left),(ra,rp,rt,rf,right)][i]
        # remove pale spill from the rim of the silhouette
        c=src.astype('f')
        ring=1-er(whole,2)
        weight=ring*clip((c[:,:,0]-c[:,:,2]+4)/26)*s(53,133,c.mean(2))
        c=blend(c,np.minimum(c,24.),weight)
        self.arm,self.basis=forearm(i,arm,c)
        self.thumb=Part(c,thumb)
        # reveal the underlying palm shell as the opposing digit swings
        m=np.minimum(1,dil(thumb,1)+dil(np.maximum.reduce(fingers),1))
        m=gauss(m,.63)
        x=X-(850 if i else 218)
        y=Y-(495 if i else 540)
        a=(x*(1-2*i)+y*.21)
        g=(5+9*s(-7,-30,a)+11*np.exp(-((a+16)/4)**2)+4*np.exp(-((a+7)/3)**2))
        d=np.hypot(x,y)
        g+=np.exp(-((d-18)/1.6)**2)*14+8*s(21,18,d)
        g+=1.2*np.random.default_rng(i).normal(size=g.shape)
        cpal=blend(c,g[:,:,None]*vec(.9,.94,1.24),m)
        self.palm=Part(cpal,palm)
        self.digits=[]
        for j,f in enumerate(fingers):
            joint=hinges[i][j]
            flange=poly([joint[0]+np.cos(t)*6 if k==0 else joint[1]+np.sin(t)*6 for t in np.arange(0,6.28,.32) for k in range(2)])
            above=s(2,-2,Y-joint[1]-(X-joint[0])*(1-2*i)*.43)
            cover=np.maximum(flange,f*(above>.025))
            base=np.maximum(flange,f*(above<.975))
            tex=blend(c,np.full_like(c,11),1-clip(dil(f,1)))
            self.digits.append((Part(tex,base),Part(tex,cover)))
    def parts(self,M,armang,bend,oppose,illum,behind,front):
        i=self.i
        sg=1-2*i
        joint=wrists[i]
        wrist=point(M,joint)
        scale=np.linalg.norm(M[:2,0])
        # solve for proximal link direction separately from the wrist roll
        link=pose(vec(0,0),wrist,armang,scale**.80)
        self.arm.draw(front,link,illum)
        self.palm.draw(front,M,illum)
        for j in range(3,-1,-1):
            a=(40+1.7*j)*bend*sg
            b=(42-3*j)*bend*sg
            F=M@turn(knuckles[i][j],a)
            G=F@turn(hinges[i][j],b)
            p0,p1=self.digits[j]
            dst=behind if j>0 else front
            p0.draw(dst,F,illum)
            p1.draw(dst,G,illum)
        T=M@turn(pivots[i],(118 if i==0 else -68)*oppose)
        self.thumb.draw(front,T,illum)
origin=vec(562,452)
def motion(t):
    # Approach, oppose, raise, carry, touch down, release, clear.
    carry=s(55,84,t)
    h=s(45,62,t)*(1-s(74,88,t))
    scale=(1+.182*carry)*(1+.112*h)
    center=origin+vec(31,157)*carry+vec(-3,-57+13*carry)*h
    angle=-5.2*carry+2*h
    F=pose(origin,center,angle,scale)
    hands=[]
    for i in range(2):
        sign=1-2*i
        tt=t-i*1.55
        approach=s(1,34,tt)
        close=s(28,44,tt)
        release=s(88,100,tt)
        leave=s(95,118,tt)
        take=close-release
        move=approach-leave
        bend=.145*move+.855*take
        oppose=.48*s(9,34,tt)+.52*s(31,44,tt)-.64*s(88,101,tt)-.36*s(98,118,tt)
        size=[.838,.854][i]
        pad=pads[i]
        # The contact frame is fixed to the object for the entire carry.
        goal=point(F,vec(511 if i==0 else 610,450)) 
        dest=mix(pad,goal,approach)
        dest+=vec(-sign*(44*(approach-close)+67*release),-18*(approach-close)-15*release)
        dest+=vec(0,-34 if i==0 else -15)*4*approach*(1-approach)
        dest=mix(dest,pad+vec(12*sign,4),leave)
        dest[1]-=4*leave*(1-leave)*14
        ang=mix(0,-sign*(4*approach+3*close)+angle,approach)
        ang=mix(ang,-sign*2,leave)
        factor=mix(1,scale*size,approach)
        factor=mix(factor,1,leave)
        hand=pose(pad,dest,ang,factor)
        proximal=mix(starts[i],sign*(35+6*close+3*carry-4*release-5*h),approach)
        proximal=mix(proximal,starts[i]+sign*2,leave)
        hands.append((hand,proximal,bend,oppose,1+move*(.05+.065*h)))
    return F,hands,h,carry
def layer():return np.zeros((H,W,4),'f')
def paint(a,b):
    a*=1-b[:,:,3:]
    a+=b[:,:,:3]
def shadow(a,transform,r):
    # Evaluate broad penumbras at reduced resolution.
    mat=transform[:2].copy()/4
    mat[:,:2]*=2
    tmp=cv2.warpAffine(cv2.resize(a,(W//2,H//2),interpolation=cv2.INTER_AREA),mat,(W//4,H//4))
    return cv2.resize(gauss(tmp,max(.4,r*.25)),(W,H))
class Scene:
    def __init__(self):
        self.table=table()
        self.bots=[Robot(i) for i in range(2)]
        self.item=Part(src,fruit,soft=.45)
        self.slow=s(1,23,cv2.distanceTransform((np.maximum(left,right)<.05).astype('uint8'),cv2.DIST_L2,5))
    def render(self,t):
        if t==0:return src.copy()
        F,hands,h,carry=motion(t)
        bg=self.table.copy()
        obj=layer()
        # Sample robot motion over a short shutter interval. Keep the
        # background stationary and integrate foreground coverage in time.
        samples=[motion(t-.091),(F,hands,h,carry),motion(t+.091)]
        if 45<=t<=88:
            for sf,_,sh,sc in samples:
                one=layer()
                self.item.draw(one,sf,1+.06*sh+.025*sc)
                obj+=one/3
        else:
            self.item.draw(obj,F,1+.06*h+.025*carry)
        center=point(F,origin)
        # The cast shadow follows the table plane while the fruit rises.
        cx,cy=center+vec(1,21+h*(57-11*carry)+5*carry)
        sy=1+.18*carry
        ex=(X-cx)/sy;ey=(Y-cy)/sy
        soft=np.exp(-.5*((ex/(42+9*h))**2+(ey/(21+8*h))**2))
        contact=np.exp(-.5*((ex/27)**2+((ey-14)/8)**2))
        fine=shadow(obj[:,:,3],pose(center,(cx,cy-7),0,1-.14*h),5+14*h)
        dark=soft*(.245-.146*h)+contact*.44*(1-h)**4+fine*(.12-.05*h)
        bg*=1-dark[:,:,None]*np.array([.91,.99,1.04],dtype='f')
        backs=layer()
        fronts=layer()
        for i,(bot,hand) in enumerate(zip(self.bots,hands)):
            rear,fore=layer(),layer()
            for _,sample,_,_ in samples:
                r,f=layer(),layer()
                bot.parts(*sample[i],r,f)
                cv2.accumulate(r,rear)
                cv2.accumulate(f,fore)
            rear*=1/3
            fore*=1/3
            both=np.maximum(fore[:,:,3],rear[:,:,3])
            prox=s(1,38,t)-s(96,118,t)
            pad=point(hand[0],pads[i])
            shift=(1-2*i)*((1-prox)*60+prox*(9+15*h))
            M=pose(pad,pad+vec(shift,41*(1-prox)+prox*(16+57*h)),0,1)
            M[0,0]-=.38*(1-prox)+.08*prox
            M[0,2]+=(.38*(1-prox)+.08*prox)*pad[0]
            shade=shadow(both,M,11+10*h)
            wide=shadow(both,M,23+13*h)
            bg*=1-((.35*shade+.17*wide)*(1-.3*h))[:,:,None]
            paintshadow=shadow(fore[:,:,3],pose(pad,pad+vec(1,6)),5)
            obj[:,:,:3]*=1-.36*paintshadow[:,:,None]
            backs+=rear
            fronts+=fore
        paint(bg,backs)
        paint(bg,obj)
        paint(bg,fronts)
        if t<12:
            local=self.slow*(1-dil(np.maximum(backs[:,:,3],fronts[:,:,3]),2))
            weight=mix(s(1,3.7,t),s(1,12,t),local)
            bg=blend(src,bg,weight)
        return u8(bg)

if __name__=='__main__':
    import time
    start=time.monotonic()
    scene=Scene()
    frames=[]
    for k in range(120):
        frames.append(scene.render(k))
        if (k+1)%20==0:print(k+1,'frames in %.1f s'%(time.monotonic()-start),flush=True)
    assert np.array_equal(frames[0],src)
    artifact_io.save(frames,root)
    print('Saved RGB sequence in %.1f s'%(time.monotonic()-start),flush=True)
