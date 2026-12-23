"""Reproject the cut, the two pieces of fruit and the reflections from the still."""
import sys, os
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
try:
    import numpy as np
    import cv2
    import scipy
    import PIL
except ImportError:
    # The local python installation has its scientific packages in a venv.
    for d in (Path.home()/'.venvs').glob('*/lib/python%d.%d/site-packages'%sys.version_info[:2]):
        if all((d/m).is_dir() for m in ('numpy','cv2','scipy','PIL')):
            sys.path.append(str(d))
            break
    import numpy as np
    import cv2
from scipy.interpolate import CubicSpline,PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from PIL import Image
import artifact_io
cv2.setNumThreads(1)
root=Path(__file__).resolve().parent
still=np.asarray(Image.open(root/'first_frame.png').convert('RGB'))
H,W=still.shape[:2]
rng=np.random.default_rng(1425)
C,S=np.cos(np.deg2rad(40)),np.sin(np.deg2rad(40))
def xy(i,j):
    return 340.+C*(i-570)-S*(j-400),190.+S*(i-570)+C*(j-400)
def ij(x,y):
    return 570.+C*(x-340)+S*(y-190),400.-S*(x-340)+C*(y-190)
def f(x):
    return np.asarray(x,dtype='f')
def sat(a):
    return np.clip(a,0.,1.)
def sm(x):
    x=sat(x)
    return x*x*(3-2*x)
def lerp(a,b,t):
    if np.ndim(t)==2 and np.ndim(a)==3:t=t[:,:,None]
    return a+(b-a)*t
def uint(x):
    return np.uint8(np.clip(x+.5,0,255))
def blur(a,r):
    return cv2.GaussianBlur(a,(0,0),r)
def sample(pic,x,y,mode=cv2.INTER_LINEAR):
    return cv2.remap(pic,f(x),f(y),mode,borderMode=cv2.BORDER_REPLICATE)
def photo(x,y):
    return f(sample(still,*ij(x,y),cv2.INTER_CUBIC))
def curve(points):
    a,b=np.array(points).T
    knots=np.arange(-1600,2200.25,.25)
    table=f(PchipInterpolator(a,b)(np.clip(knots,a[0],a[-1])))
    def fn(x):
        q=(x+1600)*4
        if np.isscalar(q):return float(np.interp(x,a,b)) if not -1600<x<2200 else float(table[round(q)])
        k=np.int32(q)
        return table[k]+(q-k.astype('f'))*(table[k+1]-table[k])
    return fn

spine=curve([(85.6,171.6),(100,167.1),(120,162.75),(140,158.35),(160,154.5),(180,150.65),(200,147.2),(220,144.1),(240,141.25),(260,138.6),(280,136.55),(300,134.5),(320,133.1),(340,131.65),(360,130.5),(380,129.35),(400,128.35),(420,127.45),(450,126.45),(480,125.63),(540,124.1),(600,122.64),(660,121.55),(750,120.35),(820,119.38),(900,119),(958,118.6),(990,117.5),(1080,116),(1400,115)])
edge=curve([(85.6,171.6),(100,176.5),(120,182.1),(140,186.9),(160,191.3),(180,195.3),(200,198.8),(220,202),(260,208.8),(300,214.3),(340,218.6),(390,222.6),(450,226.6),(500,229.7),(550,232.4),(610,234.8),(670,235.4),(740,234.5),(800,233),(838,231.7),(850,230.7),(860,226.8),(875,215.1),(890,201.7),(905,190.3),(918,183.8),(933,180.1),(954,179.8),(979,182),(1010,188),(1100,190),(1400,193)])
def steelmask(x,y):
    return np.minimum((y-spine(x)),edge(x)-y)

# Curves on the two skins, in the coordinates of the plane of the blade.
front_top=[(219.1,201.6),(224,199.9),(235,198),(244,196),(247,199),(254,202),(251,207),(257,210),(263,207),(268,201),(273,191),(285,187),(300,185),(305,181),(313,177.5),(324,177),(336,180),(344,180),(354,179),(365,178),(374,173),(384,170),(391,166.8),(401,167),(414,165.6),(428,164.8)]
front_skin=[(437,170),(444,181),(447.5,197),(446.3,216),(441,234),(430,251),(416,264),(396,276),(370,284),(348,287.7),(323,286),(299,280),(275,268),(257,251),(241,230),(227,215)]
front=front_top+front_skin
rear_top=[(219,201.6),(222,183),(229,162),(241.6,141),(255,128),(268,116),(281,107.5),(295,99.3),(314,91.5),(335,86.2),(353,83.45),(371,85.1),(386,89.6),(399,98.1),(409,111.7),(413.7,126.6),(416,145),(428,164.8)]
rear_base=[(421,185),(408,205),(389,224),(364,239),(332,251),(305,256),(281,257),(260,251),(243,240),(229,222)]
chord=curve([(219,201.6),(243,198),(258,196),(276,192),(294,186),(309,181),(321,182),(334,184),(347,182),(370,177),(389,170),(407,167),(428,164.8)])
# Rasterise a smooth closed spline at subpixel precision.
def path(p):
    p=np.array(p+[p[0]],float)
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1)**.6)]
    return f(CubicSpline(d,p,bc_type='periodic')(np.linspace(0,d[-1],len(p)*20)))
def silhouette(pts,x,y,soft=.65):
    x0,y0=np.min(pts,0)-6
    w,h=np.int32((np.ptp(pts,axis=0)+12)*4+2)
    mask=np.zeros((h,w),'uint8')
    cv2.fillPoly(mask,[np.int32((pts-[x0,y0])*4+.5)],255)
    mask=blur(f(mask)/255,soft*4)
    return cv2.remap(mask,f((x-x0)*4),f((y-y0)*4),1)
def g(x,y,a,b,w,h,tilt=0):
    return np.exp(-.5*(((x-a-tilt*(y-b))/w)**2+((y-b)/h)**2))

J,I=np.indices((H,W),dtype='f')
X,Y=xy(I,J)
def clean_plate():
    # Restore the glass from along the same side of the board. Preserve the
    # bevel by transporting its image parallel to the edge.
    cut=(steelmask(X,Y)>-4.4)&(X>80)
    fruit=((X-333)/125)**2+((Y-186)/112)**2<1
    fruit|=(silhouette(path(front),X,Y)>.01)|(silhouette(path(rear_top+rear_base),X,Y)>.01)
    reflection=(X>58)&(X<219)&(np.abs(Y-228)<7)
    cut|=fruit|reflection
    d=cv2.distanceTransform(np.uint8(~cut),cv2.DIST_L2,5)
    weight=sm(1-d/27)
    dx=228+37*sm((650-I)/200)
    dy=dx*.568-1.5-95*sm((I-998)/140)
    sx=I+dx
    sy=J+dy
    patch=f(sample(still,sx,sy,cv2.INTER_CUBIC))
    patch=lerp(patch,f(sample(still,I+284,J+59,cv2.INTER_CUBIC)),sm((J-467)/42))
    orig=f(still)
    # Keep the local illumination and grain contrast from the surrounding
    # annulus. Eliminate the original soft orange bounce below the peel.
    warm=g(I,J,578,523,84,49,-.2)
    orig+=warm[...,None]*f([-15,5,17])
    ref=sm(d/24)
    diff=(orig-patch)*ref[...,None]
    def broad(u):
        return cv2.resize(blur(cv2.resize(u,(256,144),interpolation=3),10),(W,H),interpolation=2)
    corr=broad(diff)/(.05+broad(ref))[...,None]
    patch+=corr
    return lerp(orig,patch,weight)
plate=clean_plate()

# Thin-plate interpolation between landmarks on a turning piece. Pairs
# of landmarks on each lip let the peel and membrane foreshorten separately.
class Map:
    def __init__(self,src,dst):
        self.p=np.array(src)/100
        n=len(src)
        a=np.column_stack([np.ones(n),self.p])
        k=self.phi(self.p[:,0],self.p[:,1])
        mat=np.block([[k+np.eye(n)*.00008,a],[a.T,np.zeros((3,3))]])
        self.coef=f(np.linalg.solve(mat,np.vstack([dst,np.zeros((3,2))])))
    def phi(self,x,y):
        r=(x[...,None]-self.p[:,0])**2+(y[...,None]-self.p[:,1])**2
        return r*np.log(r+1e-8)
    def warp(self,x,y):
        x=f(x)/100
        y=f(y)/100
        a,b,c=self.coef[-3:]
        out=f(self.phi(x,y))@self.coef[:-3]+a+x[...,None]*b+y[...,None]*c
        return out
    def __call__(self,ps):
        return self.warp(*np.array(ps).T)
    def inverse_grid(self,x,y):
        h,w=x.shape
        grid=self.warp(cv2.resize(x,((w+3)//4,(h+3)//4),interpolation=3),
                       cv2.resize(y,((w+3)//4,(h+3)//4),interpolation=3))
        return cv2.resize(grid,(w,h),interpolation=1).transpose(2,0,1)

axis=f([[219,201.6],[246,197],[280,190],[325,183],[369,176],[406,167],[428,165]])
pivot=f([325,184])
F0=np.vstack([axis,[[245,230],[273,245],[313,253],[348,255],[389,247],[425,226],[441,203],
                   [258,252],[299,280],[348,287],[396,276],[430,251],[447,207],[443,180],
                   [285,216],[330,218],[386,207]]])
# Offsets of the front rim after rolling towards the lens.
F1=np.vstack([axis,[[232,238],[248,268],[279,288],[314,293],[358,287],[407,261],[427,222],
                   [245,269],[276,299],[316,309],[371,299],[420,265],[439,222],[438,189],
                   [269,237],[312,242],[371,223]]])
T0=np.vstack([axis,[[222,183],[241,141],[268,116],[295,99],[335,86],[371,85],[399,98],[414,127],[416,145],
                   [275,146],[330,124],[385,128]]])
T1=np.vstack([axis,[[218,194],[220,178],[231,166],[244,159],[269,149],[302,143],[346,143],[388,151],[405,157],
                   [251,177],[286,163],[340,155]]])
B0=np.vstack([axis,rear_base,[[264,225],[316,219],[379,199]]])
B1=np.vstack([axis,[[437,198],[433,229],[412,255],[384,277],[349,291],[313,295],[277,289],[247,272],[229,249],[219,222],
                   [263,247],[322,243],[387,215]]])
back_seam=[(428,165),(409,167),(392,169),(382,172),(366,173),(354,177),(348,177),(336,179),(322,178),(310,181),(295,188),(285,189),(273,192),(262,191),(254,195),(241,195),(230,198),(219,201.6)]
def texture():
    # Fill the part of the rear quarter that is initially hidden. Continue
    # its exposed membranes and borrow the grain of a facing citrus segment.
    y,x=f(np.mgrid[60:330:.5,185:470:.5])
    z=spine(x)-2.4
    t=sm((y-z+8)/12)
    ys=y-np.maximum(y-z+6,0)*.71
    ys=np.minimum(ys,z)
    top=photo(x,ys)
    # The hidden part of the other segment curves down to the central seam.
    k=chord(x)
    dist=k-y
    a=[[219,201],[246,197],[280,191],[313,181],[349,177],[388,170],[411,167],[428,165],
       [224,180],[241,141],[268,116],[295,100],[335,86],[368,86],[399,98],[414,127],[416,145],
       [241,168],[260,145],[286,121],[332,105],[375,107],[402,126],
       [268,172],[292,156],[317,156],[357,142],[380,148]]
    b=[[219,202],[249,206],[276,193],[310,186],[351,187],[387,173],[411,169],[428,165],
       [239,227],[264,256],[298,278],[326,285],[365,284],[402,271],[431,248],[447,206],[445,183],
       [249,222],[269,238],[291,251],[338,260],[380,250],[423,225],
       [273,217],[294,232],[325,212],[367,219],[395,196]]
    u,v=Map(a,b).inverse_grid(x,y)
    fibers=blur(f(rng.normal(0,1,x.shape)),.84)
    hidden=photo(u+.31*fibers,v+.35*fibers)
    inner=sm((x-247)/18)*sm((409-x)/22)*sm((dist+8)/24)
    neutral=photo(302+17*np.sin(x/23)+.15*dist,227+.1*dist+3*np.sin(x/8))
    thread=blur(sm((hidden[...,2]-63)/100),4.8)*inner
    hidden=lerp(hidden,neutral,sat(thread*1.52)*.63)
    hidden-=sm((23-dist)/26)[...,None]*f([24,18,14])
    hidden+=inner[...,None]*f([22,34,37])
    hidden+=f([14,17,20])*sm((dist+7)/39)[...,None]
    white=sm((12-dist+3*np.sin(x/12)+fibers*6)/14)*sm((x-248)/20)
    hidden=lerp(hidden,f([232,202,173]),.54*white)
    top=lerp(top,hidden+fibers[...,None]*6,t)
    # Landmark map from cut surface to membrane texture. Reverse direction
    # along the fruit's axis to pick up the opposite end's peel.
    a=[[219,202],[238,199],[263,195],[297,186],[335,181],[370,175],[404,167],[428,165],
       [220,223],[229,249],[247,272],[277,289],[313,295],[349,291],[384,277],[412,255],[433,229],[437,198],
       [239,241],[275,272],[320,280],[378,259],[414,226],[416,188],
       [269,212],[310,226],[348,216],[389,202]]
    b=[[428,165],[411,167],[388,169],[365,179],[328,179],[294,187],[265,207],[219,201],
       [442,182],[446,207],[435,239],[415,260],[380,274],[342,279],[304,270],[269,251],[248,229],[234,214],
       [435,211],[409,241],[369,255],[310,250],[268,232],[249,211],
       [388,194],[351,211],[320,207],[283,207]]
    u,v=Map(a,b).inverse_grid(x,y)
    # Render juice vesicles and fine streaks of pith in local radial coordinates.
    dx=x-320
    dy=y-chord(x)
    r=np.hypot(dx,dy)
    ang=np.arctan2(dx,dy)
    n=f(rng.normal(0,1,r.shape))
    wav=blur(n,2)*6
    tex=photo(u+.46*wav,v+.4*blur(n,1))
    skin=sat((tex[:,:,0]-tex[:,:,2]-43)/87)
    thread=sm((u-340)/25)*sm((427-u)/17)*sm((v-178)/8)*sm((221-v)/12)*(1-skin)
    tex=lerp(tex,photo(298+(u-372)*.59,215+(v-195)*.55),thread*.87)
    # The newly opened surface catches more light than the inner cavity.
    valley=sm((dy-5)/26)*sm((118-r)/17)
    tex+=valley[...,None]*f([31,22,12])
    tex=lerp(tex,tex*f([1.02,.91,.89])+f([7,4,3]),.8)
    highlight=np.zeros_like(x)
    for th in [-1.19,-.67,-.19,.32,.81,1.23]:
        offset=r*(ang-th)+np.sin(r/10+th*31)*1.6+wav*.44
        highlight+=np.exp(-.5*(offset/1.05)**2)*(.34+.14*np.sin(r*.17+th))
    seeds=f(rng.uniform(0,1,(240,560)))
    fleck=sample(seeds,ang*80+265,r*.68,cv2.INTER_CUBIC)
    hi=sm((fleck-.75)/.31)*.14
    tex=lerp(tex,f([255,222,166]),(highlight+hi)*valley*sm((r-20)/40))
    tex+=((wav*1.8+n*2+6*(fleck-.45))*sat((dy+10)/17))[...,None]
    return top,tex
rear_tex,flesh=texture()
soft_flesh=blur(flesh,2.1)
def spring(t,damping=3.2,omega=9):
    t=max(0.,t)
    return 1-np.exp(-damping*t)*(np.cos(omega*t)+damping/omega*np.sin(omega*t))
def pose(t,near):
    pressure=sm(t/2.65)
    relax=sm((t-2.67)/.21)
    rocking=spring(t-2.65 if near else t-2.71,4.95 if near else 4.55,9.45 if near else 8.95)
    a=.12*pressure+(.62 if near else .73)*rocking
    slide=sm((t-2.68)/.36)
    if near:
        shift=f([3,14])*pressure+f([25,50])*rocking+f([8,9])*slide
        phi=.055*rocking+.05*slide
    else:
        shift=f([-5,-8])*pressure+f([-25,-54])*rocking+f([-13,-11])*slide
        phi=-.073*rocking-.044*slide
    squeeze=pressure*(1-relax)
    shift+=f([-5,6])*squeeze
    def project(p,q):
        mat=f([[np.cos(phi),-np.sin(phi)],[np.sin(phi),np.cos(phi)]])
        pts=lerp(p,q,a)-pivot
        pts=pts*f([1+.028*squeeze,1-.046*squeeze])
        return pts@mat.T+pivot+shift
    return project,a,shift

def portion(under,x,y,t,part):
    near=part=='near'
    project,a,shift=pose(t,near)
    if near:p,q,line=F0,F1,front
    elif part=='cap':p,q,line=T0,T1,rear_top+rear_base
    else:p,q,line=B0,B1,back_seam+rear_base[::-1]
    dest=project(p,q)
    # The rim of the rear top ends at the pith, just behind the new cut.
    if part=='cap':
        line=rear_top+[(413,177),(371,187),(331,191),(286,200),(248,204)]
    pts=Map(p,dest)(path(line))
    alpha=silhouette(pts,x,y,.62 if near else .76)
    if not near and part=='cut':
        # The top half of the seam is in the shadow of the blade.
        alpha*=sm((t-0.02)/.38)
    if part!="cut":u,v=Map(dest,p).inverse_grid(x,y)
    if near:
        c=photo(u,v)
        gleam=g(u,v,327,220,83,42)
        c+=a*gleam[...,None]*f([26,17,10])
        detail=sample(flesh,(u-185)*2,(v-60)*2)-sample(soft_flesh,(u-185)*2,(v-60)*2)
        c+=a*detail*.38*gleam[...,None]
        c+=a*g(u,v,381,255,52,8)[...,None]*f([3,11,6])
    elif part=='cap':
        c=sample(rear_tex,(u-185)*2,(v-60)*2,cv2.INTER_CUBIC)
        c*=1-.08*a
    else:
        u,v=Map(dest,q).inverse_grid(x,y)
        c=sample(flesh,(u-185)*2,(v-60)*2,cv2.INTER_CUBIC)
        c*=.75+.25*a
    if not near:
        # As the steel moves away it lets more skylight reach the wet pith.
        da,db,dk=knife_pose(t)
        shadow=sm((y-spine(x-da)-db-dk*(x-300)+36)/35)*sm((3.47-t)/.44)
        c-=shadow[...,None]*f([26,23,19])*sm(t/.57)
    return lerp(under,c,alpha)

def make_steel():
    y,x=f(np.mgrid[105:248:.5,70:1320:.5])
    tex=photo(x,y)
    z=spine(x)
    e=edge(x)
    # Continue the repeated hollow-ground scallops beneath the fruit.
    # Sample along the length of the blade, preserving their changing pitch.
    u=curve([(170,383),(220,431),(279,482),(333,530),(385,576),(435,618),(481,659),(530,700)])(x)
    v=y-e+edge(u)
    w=x+.50*(y-e+31)
    sub=photo(u,v)
    sub+=lerp(f([-37,-44,-48]),f([7,17,23]),sm((x-221)/224)[...,None])
    sub-=sm((v-205)/-33)[...,None]*f([3,3,3])
    plain=photo(162+(x-210)*.5,157+32*sat((y-z)/(e-z+.1)))
    plain+=sm((x-183)/72)[...,None]*f([9,13,12])
    sub=lerp(plain,sub,sm((w-245)/18)*sm((u-450)/7))
    sub+=sm((x-353)/74)[...,None]*f([13,15,15])
    blend=sm((x-183)/33)*sm((457-x)/9)*sm((y-z-5)/3)
    tex=lerp(tex,sub,blend)
    # Preserve the original bright fine line along the spine.
    trim=sm((x-168)/65)*sm((453-x)/12)*sm((y-z-4)/6)
    tex=lerp(tex,sub,trim*.77)
    # Neutralise a small exposure step at the nearer bevel.
    rep=photo(x+47,y+3.2)
    tex=lerp(tex,rep,sm((w-404)/14)*sm((458-w)/7)*sm((y-z-8)/20))
    # Out-of-frame continuation of the bolster, then the handle.
    l=y-z
    d=e-y
    h=f([87,83,86])+sm((x-870)/81)[...,None]*f([14,17,24])
    h+=np.exp(-((l-5)/1.5)**2)[...,None]*f([28,34,47])
    h+=np.exp(-((d-7)/7)**2)[...,None]*f([8,11,16])
    h+=np.exp(-((x-948+(.2*(y-157)))/16)**2)[...,None]*f([36,40,44])
    tex=lerp(tex,h,sm((x-850-.7*(y-120))/30))
    junction=x-966+.20*(y-150)
    h=f([33,32,37])+np.exp(-((l-12)/10)**2)[...,None]*f([15,17,19])
    h+=np.exp(-((l-3)/2)**2)[...,None]*f([27,31,36])
    h-=np.exp(-((d-6)/6)**2)[...,None]*f([9,10,11])
    h+=np.exp(-((junction-2)/1.8)**2)[...,None]*f([16,15,17])
    rr=np.hypot(x-1022+.43*(y-151),.67*(y-151))
    h=lerp(h,f([113,113,116])+((y-150)*2)[...,None],sm((6.5-rr)/1.8))
    tex=lerp(tex,h,sm((junction+1)/3))
    tex+=sm((x-870)/70)[...,None]*rng.normal(0,1.1,x.shape)[...,None]
    # Extract a blurred environment reflection, so its position on the
    # surface follows the citrus instead of the gliding steel.
    yy=np.clip(y,spine(x)+9,chord(x)-5)
    ref=photo(x,yy)-sample(tex,(x-70)*2,(yy-105)*2)
    ref=blur(ref,6)*sm((x-198)/40)[...,None]*sm((463-x)/34)[...,None]
    ref=lerp(ref,f([17,-4,-16]),sm((155-y)/44)*.78)
    return tex,ref
metal,orange_ref=make_steel()
# The edge makes tangential contact with the inclined projection of the
# worktop. Follow the point of contact during the last rocking stroke.
times=[0,.23,.68,1.02,1.46,1.78,2.16,2.40,2.67,2.78,3.03,3.16,3.42,3.86,4.32,5]
stroke=PchipInterpolator(times,[0,26,69,42,-35,-16,51,68,37,30,31,42,118,354,663,995])
gap=PchipInterpolator(times,[44.7,40,32,27,22,19,13,8,.4,.1,.3,7,69,216,394,602])
tilt=PchipInterpolator(times,[0,.002,-.003,.008,.029,.026,.01,.005,.022,.029,.028,.023,.007,-.028,-.065,-.09])
def knife_pose(t):
    a=float(stroke(t))
    k=float(tilt(t))
    m=300-a
    b=259.-float(gap(t))-edge(m)
    # Take over from contact guidance when the point is clear of the board.
    b-=sm((t-3.26)/.49)*40
    return a,b,k
def knife(pic,x,y,t):
    a,b,k=knife_pose(t)
    height=y-b-k*(x-300)
    u=x-a+.74*k*(x-300)+.38*k*(height-179)
    v=height
    cut=(u>82)&(u<1310)&(v>105)&(v<245)
    if not cut.any():return
    j,i=np.nonzero(cut)
    xx,yy=x[j,i],y[j,i]
    u,v=u[j,i],v[j,i]
    z=spine(u)
    e=edge(u)
    alpha=sm(.5+np.minimum(v-z,e-v)/(1.33+1.7*sm((u-611)/272)))*sm((u-85)/1.4)
    def lookup(arr,m,n):
        w=512
        pad=(-len(m))%w
        return sample(arr,np.pad(m,(0,pad)).reshape(-1,w),np.pad(n,(0,pad)).reshape(-1,w),cv2.INTER_CUBIC).reshape(-1,3)[:len(m)]
    col=lookup(metal,(u-70)*2,(v-105)*2)
    p,a1,drift=pose(t,True)
    h=xx-drift[0]
    r=yy-drift[1]
    ref=lookup(orange_ref,(h-70)*2,(r-105)*2)
    amount=(1-.84*sm((t-2.64)/.39))*(1-sm((t-3.01)/.46))
    col+=ref*(sm((v-z-5)/5)*amount)[:,None]
    # The reflected strip of soft light changes with the blade angle.
    band=22*np.exp(-((u-510-210*np.sin(36*k-.4*t))/145)**2)-15*np.exp(-((u-426)/136)**2)
    col+=(band*sm(t/.32)*sm((v-z)/15)+5.2*np.sin(40*k-.3*t)*sm((u-150)/260))[:,None]
    col+=amount*(sm((v-z-6)/5)*np.exp(-((h-333)/100)**4)*sm((r-150)/40))[:,None]*f([1,-6,-13])
    pic[j,i]=lerp(pic[j,i],col,alpha[:,None])

def shadows(out,x,y,i,j,t):
    # Warm diffuse light in the pebbled glass and tighter contact shadows
    # beneath the curved rinds. Each patch follows the rolling contact.
    sep=sm((t-2.5)/.62)
    warm=g(i,j,578,523,84,49,-.2)
    out+=((1-sep)*warm)[...,None]*f([15,-5,-17])
    for near in (False,True):
        _,rot,delta=pose(t,near)
        px,py=ij(*(pivot+delta))
        px+= (1 if near else -1)*(13-13*rot)
        py+=98+rot*(2 if near else -3)
        warm=g(i,j,px+5,py+38,63,38,.07)
        soft=g(i,j,px+13,py+3,62,23,.05)
        occlusion=g(i,j,px,py,45,10,.30)
        out+=sep*warm[...,None]*f([20,-5,-17])
        out-=((soft*.19+occlusion*.41)*(.19+.81*sep))[...,None]*f([87,100,101])
    # Shallow reflections and a contact line on the textured surface.
    a,b,k=knife_pose(t)
    u=x-a+.74*k*(x-300)
    e=edge(u)+b+k*(x-300)
    height=np.maximum(0,259+.157*(x-300)-e)
    vis=sm((u-83)/16)*sm((658-x)/20)*(1-sm((t-3.14)/.20))
    line=np.exp(-.5*((y-e-height*.77)/(5+.22*height))**2)*vis
    out-=line[...,None]*f([15,15,14])*(.22+.78*sm(t/2.6))
    echo=np.exp(-.5*((y-229-.022*(x-140)-a*.15+.72*b)/(.72+.009*height))**2)
    out+=(echo*vis*sm((245-u)/61)*(1-sm(t/1.7)))[...,None]*f([27,33,44])
    out-=((np.exp(-((y-e-1)/2.45)**2)*vis*sm((8-height)/8)))[...,None]*f([36,34,30])

box=np.s_[140:684,292:864]
def render(t):
    im=plate.copy()
    x,y=X[box],Y[box]
    shadows(im[box],x,y,I[box],J[box],t)
    for part in ['cap','cut']:
        im[box]=portion(im[box],x,y,t,part)
    knife(im,X,Y,t)
    im[box]=portion(im[box],x,y,t,'near')
    return im

def frames_rgb():
    # Preserve the exact locked background outside the exposed region. Ease
    # changes in the penumbra at the transition away from the source still.
    far=sm((-steelmask(X,Y)-2)/5)
    in_fruit=np.maximum(silhouette(path(front),X,Y),silhouette(path(rear_top+rear_base),X,Y))
    far*=sm(1-blur(in_fruit,2.1)*3)
    delta=(f(still)-render(0))*far[...,None]
    yield still
    for n in range(1,120):
        # Temporal supersampling with a short shutter for the release and lift.
        taps=1
        if 63<=n<=74:taps=5
        if 75<=n<=79:taps=3
        if 80<=n<=97:taps=5
        if n<63 and abs(stroke.derivative()(n/24))>115:taps=2
        if n>100:taps=1
        im=0.
        for a in range(taps):
            t=(n+.30*((a+.5)/taps-.5))/24
            im=im+render(t)
        im*=1./taps
        if n<11:im+=delta*(1-sm(n/11))
        yield uint(im)
        if n%12==0:print('Rendered',n,flush=True)


class FrameSequence:
    def __len__(self):
        return 120
    def __getitem__(self,i):
        if i<0 or i>=120:raise IndexError
        return np.load(cache/f'{i:03}.npy')

if __name__=='__main__':
    cache=root/'.tmp'/'rgb'
    cache.mkdir(exist_ok=True,parents=True)
    if '--pack' not in sys.argv:
        for i,frame in enumerate(frames_rgb()):
            np.save(cache/f'{i:03}.npy',frame)
    if '--render' not in sys.argv:
        frames=FrameSequence()
        artifact_io.save(frames, root)
        print('Saved',len(frames),'RGB frames')
        for i in range(len(frames)):
            (cache/f'{i:03}.npy').unlink()
