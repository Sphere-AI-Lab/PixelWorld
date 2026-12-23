from pathlib import Path
import numpy as np, cv2 as cv, math
from PIL import Image,ImageDraw,ImageFont
import artifact_io
cv.setNumThreads(1)
D=Path(__file__).resolve().parent
def rgb(v):return np.array(v,np.float32)
def col(a):return a[...,None]
def sat(x):return np.clip(x,0,1)
def sm(a,b,x):
    u=sat((x-a)/(b-a))
    return u*u*(3-2*u)
def mix(a,b,f):return a+(b-a)*col(f)
def g(x):return np.exp(-x*x)
def u8(c):return np.clip(c+.5,0,255).astype('uint8')
def grid(h,w):return np.indices((h,w),np.float32)[::-1]
def blur(a,s):return cv.GaussianBlur(a,(0,0),s)
def ramp(x,keys):
    return np.stack([np.interp(x,[k[0] for k in keys],[k[i] for k in keys]) for i in [1,2,3]],-1).astype('f')
def noise(rng,sh,w,h=None):
    h=h or w
    return cv.resize(rng.standard_normal((max(2,round(sh[0]/h)),max(2,round(sh[1]/w))),dtype='f'),sh[::-1],interpolation=cv.INTER_CUBIC)
def sample(img,x,y):
    return cv.remap(img,x.astype('f'),y.astype('f'),cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT)
def nebula(rng,sh,w,n,p=.62):
    return sum(noise(rng,sh,w/2**i)*p**i for i in range(n))
def earth():
    rng=np.random.default_rng(134)
    x,y=grid(740,820)
    x=x-420
    d=y-217+.265*x-.00048*x*x
    sh=y.shape
    sky=rgb([3,6,11])+col(np.exp(np.minimum(d/16,0)))*rgb([19,111,203])+col(np.exp(np.minimum(d/4,0)))*rgb([80,123,120])
    # compressed cloud bands along the limb, with turbulent eddies
    m=(940,1040)
    a,b=grid(*m)
    A=a+.13*b+nebula(rng,m,123,6)*18
    B=b+nebula(rng,m,164,6)*22
    weather=sample(nebula(rng,m,174,8,.76),A,B)
    cnoise=sample(nebula(rng,m,52,6,.8),a+weather*9,b+weather*12)
    f=weather+cnoise*.61+nebula(rng,m,11,4)*.3
    clouds=sat((f+.18)*.37)**1.4
    blanket=blur(clouds,9)
    ocean=rgb([9,62,118])+col(weather*.5+cnoise*.6)*rgb([2,6,11])+col(nebula(rng,m,202,6))*rgb([2,7,6])
    ocean*=col(1-.54*sample(blur(clouds,2),a-4,b-6))
    img=mix(ocean,rgb([205,221,237])+col(f*9),clouds)
    img=mix(img,rgb([179,217,241]),.2*blanket)
    img=sample(img,520+x*.94*(1.+d*.00045)+.18*y,31+np.sqrt(np.maximum(d,0))*34)
    img=mix(img,rgb([68,165,245]),np.exp(-np.maximum(d,0)/110)*.77)
    img=mix(img,rgb([183,235,255]),np.exp(-np.maximum(d,0)/14))
    return mix(sky,img,sm(-1,2,d))
def cabin():
    rng=np.random.default_rng(37)
    h,w=808,1368
    x,y=grid(h,w)
    dark=(13,17,22)
    c=np.zeros((h,w,3),'uint8')
    c[:]=dark
    def box(i,j,W,H,t):cv.rectangle(c,(i,j),(i+W,j+H),t,-1)
    def line(i,j,k,l,t,b=1):cv.line(c,(i,j),(k,l),t,b,cv.LINE_AA)
    def screw(i,j,r):
        for k,t in [(r+2,(42,46,48)),(r,(178,185,186)),(r-2,(92,97,100)),(r//2,(10,14,17))]:cv.circle(c,(i,j),k,t,-1)
    def panel(i,j,W,H,base):
        box(i-4,j-3,W+10,H+13,(7,11,14))
        box(i,j,W,H,tuple(v//2 for v in base))
        box(i+2,j+2,W-4,H-5,base)
        line(i+2,j,i+W-1,j,(215,225,221),2)
        for k in [i+11,i+W-11]:
            for l in [j+12,j+H-12]:screw(k,l,5)
    def typeface(word,i,j,s,t):
        cv.putText(c,word,(i,j),cv.FONT_HERSHEY_DUPLEX,s,t,1,cv.LINE_AA)
    for i in range(-22,1400,238):
        for j in range(-45,860,292):
            panel(i,j,232,285,(142,147,144))
            box(i+34,j+23,159,14,(76,80,83))
            for a in range(10):box(i+54,j+135+a*9,128,3,dark)
            panel(i+32,j+50,166,62,(73,79,82))
            for a in range(5):
                box(i+40+a*31,j+57,22,42,(15,19,23))
                box(i+42+a*31,j+71,18,19,(165,171,168))
    for i in [110,430,1263]:
        for off,b,t in [(-11,46,dark),(1,24,(184,188,184)),(-8,7,(107,115,118)),(4,4,(236,238,225))]:box(i+off,-10,b,850,t)
        for j in range(2,820,31):box(i-5,j,7,14,dark)
    # electrical equipment
    for i,j in [(206,472),(40,552),(367,625),(212,714),(1265,423),(1254,30),(7,19)]:
        panel(i,j,156,222,(188,187,171))
        panel(i+9,j+20,138,160,(43,51,56))
        typeface('PWR   DC   2',i+32,j+14,.38,dark)
        for v in range(4):
            for k in range(4):
                a,b=i+28+k*28,j+47+v*32
                box(a-7,b-6,18,15,dark)
                if rng.uniform()<.26:
                    box(a-5,b-3,13,9,[(74,255,166),(255,165,63),(116,233,255)][rng.integers(0,3)])
                else:
                    line(a-2,b+2,a+4,b-6,(158,161,159),4)
                line(a-5,b+12,a+7,b+12,(198,208,206),2)
        box(i+23,j+188,97,18,(225,217,185))
        typeface('US LAB',i+30,j+202,.47,dark)
    def cable(points,r,t):
        q=np.array(points)
        s=np.linspace(0,1,100)[:,None]
        path=sum(math.comb(len(q)-1,i)*s**i*(1-s)**(len(q)-1-i)*p for i,p in enumerate(q)).astype('i')
        for k,v,off in [(r+5,.14,3),(r,.5,0),(r-3,.8,-1),(r//3,1,-r//5)]:
            cv.polylines(c,[path+[0,off]],False,tuple(int(a*v) for a in t),k,cv.LINE_AA)
    for i in range(9):
        cable([(300+i*13,-50),(264+i*9,150),(688+i*11,113),(483+i*9,340),(360+i*17,842)],int(rng.integers(9,22)),[(198,190,172),(56,68,69),(57,78,131),(178,178,157)][i%4])
    for j in range(5):
        cable([(740,642+j*12),(1327,743+j*19),(1168+j*14,257),(1430,285+j*29)],17,[(129,134,141),(43,52,61),(220,211,197),(145,146,138),(87,96,116)][j])
        cable([(0,471+j*10),(146,462+j*10),(102,751+j*8),(-30,772+j*10)],10,(173,175,174))
    for i in [20,631,980]:
        panel(i,735,274,93,(112,121,121))
        box(i+22,748,240,32,(38,42,45))
        box(i+26,752,232,21,(194,222,240))
    for p in [(65,42),(175,42),(460,729),(1310,347)]:
        i,j=p;box(i,j,49,143,(49,55,55));box(i+5,j+2,38,134,(186,123,46))
        for off in [6,23,38]:line(i+off,j+9,i+off,j+125,(236,182,90),4)
    # roll the background equipment slightly
    c=sample(c,x+.075*(y-415),y-.075*(x-690)).astype('f')
    c*=col(.65+.18*np.sin(.017*x-.007*y)+.16*np.cos(.027*x+.016*y)+noise(rng,x.shape,72)*.084)
    # observation window
    X,Y=x-848,y-300
    r=np.hypot(X,Y/.964); ang=np.arctan2(Y/.964,X)
    c*=col(1-.85*g((r-402)/38))
    rim=np.interp(r,[0,310,313,316,320,325,334,336,347,349,351,356,361,365,366,368,371,374,376,396,398,400,402,407,412,414,421,423,426,430],
       [9,9,34,78,43,36,17,10,15,100,87,61,79,115,18,12,25,150,128,141,140,213,120,82,40,24,33,141,122,28]).astype('f')
    theta=ang+1.86
    rim*=.79+.44*np.cos(theta)*np.where(r<366,-1.,1.)+.11*np.sin(5*ang)+.09*np.cos(9*ang)+.065*np.cos(13*ang)
    rim+=g((r-379)/21)*g(np.sin(ang+1.12)*4)*100
    rim+=g((r-316)/3)*g((ang-2.32)*2)*205
    rim+=rng.normal(size=r.shape).astype('f')*3
    metal=col(rim)*rgb([.94,.999,1.06])+rgb([2,5,8])
    for R,n,rad in [(386,36,8),(356,44,4.4),(418,24,6)]:
        a=(ang+.072+np.pi/n)%(np.pi*2/n)-np.pi/n
        z=np.hypot(r-R,a*R)/rad
        v=np.interp(z,[0,.36,.41,.75,.83,.99,1.13],[16,18,139,169,216,26,24]).astype('f')
        v*=1-.4*np.sin(ang)*np.clip((r-R)/rad,-1,1)+.22*np.cos(ang)
        metal=mix(metal,col(v)*rgb([.9,.96,1]),sm(1.25,1.07,z))
    c=mix(c,metal,sm(431,429,r))
    # stencil tabs and latch fittings
    for a in [-2.58,-.63,.57,1.89,2.82]:
        i=(X*np.cos(a)+Y/.964*np.sin(a))-402
        j=Y/.964*np.cos(a)-X*np.sin(a)
        for wi,wj,t in [(39,23,[12,16,20]),(36,19,[80,85,87]),(32,17,[177,180,173]),(23,14,[39,43,46]),(16,11,[143,142,129])]:
            c[(abs(i)<wi)&(abs(j)<wj)]=t
        c[(abs(i-2)<14)&(abs(j)<7)]=[182,76,41]
    # blue skylight and reflected cabin lights
    c+=col(g((r-320)/62))*rgb([3,12,21])
    for i,j,ww,hh in [(287,49,108,8),(548,7,112,11),(1258,100,9,78),(524,783,102,6),(71,399,6,70)]:
        f=np.hypot(np.maximum(abs(x-i)-ww,0),np.maximum(abs(y-j)-hh,0))
        c+=col(2*g(f/5)+.4*g(f/17)+.2*g(f/54))*rgb([174,218,249])
    e=earth()
    window=sm(312,310,r)
    e=sample(e,X+420,Y+360)
    e*=col(1-.43*sm(274,316,r))
    e+=col(g((X+194)/33)*g((Y+130)/133)+g((X-142)/116)*g((Y+227)/9))*rgb([15,23,31])
    c=mix(c,e,window)
    c=blur(c,3.15)+.08*blur(np.maximum(c-117,0),15)
    return c
def label():
    rng=np.random.default_rng(67)
    S=3
    x,y=grid(500*S,240*S)
    x=x/S;y=y/S-250
    paper=rgb([250,242,211])+col(noise(rng,x.shape,3)*2)
    green=rgb([9,74,55])
    paper=mix(paper,green,sm(-108,-109,y+9*np.sin(x*.019)))
    paper[abs(x-120)>114]=green
    paper[(abs(x-120)<111)&(abs(x-120)>109)]=[211,142,45]
    def leaf(px,py,w,h,a):
        nonlocal paper
        U=((x-px)*np.cos(a)+(y-py)*np.sin(a))/w
        V=(-(x-px)*np.sin(a)+(y-py)*np.cos(a))/h+.19*(1-U*U)
        shp=abs(U)**1.44+abs(V)**1.55
        l=(.3+.35*U+.23*(-V)+.08*np.cos(37*(U-.47*abs(V)))+.21*(V<0)+.32*g(V/.038)+.04*noise(rng,x.shape,3))
        paper=mix(paper,rgb([9,59,24])+col(l)*rgb([115,121,21]),sm(1.03,1,shp))
    leaf(151,60,75,29,-.54)
    leaf(180,82,47,21,-.21)
    leaf(66,79,58,22,.57)
    # orange cross section on the printed sleeve
    X=x-111;Y=y-135
    r=np.hypot(X,Y)+noise(rng,x.shape,13)*.34
    phi=np.arctan2(Y,X)
    a=phi*5.5+.6+.14*np.sin(phi*4)+.11*np.cos(phi*5)
    pulp=noise(rng,x.shape,3)
    fine=sample(noise(rng,x.shape,4,12),phi*136+470,r*2)
    flesh=rgb([250,133,5])+col(fine*.55+.22*pulp+.4*np.sin(a+np.sin(4*phi))**2)*rgb([12,48,10])
    flesh+=col(55*sat(1.4*fine-1.1)*sat(pulp+.2))
    membranes=sm(2.1,.55,abs(np.sin(a))*r/5.5+.2*pulp)+sm(13,5,r+np.cos(a)*3)
    flesh=mix(flesh,rgb([255,236,171]),sat(membranes+.2*sm(4,0,abs(np.sin(a))*r/5.5)))
    flesh=mix(flesh,rgb([255,232,167])+col(7*pulp),sm(74,78,r+fine))
    flesh=mix(flesh,rgb([250,131,4])+col(pulp*8),sm(81,85,r))
    paper=mix(paper,flesh,sm(90,89,r))
    im=Image.fromarray(u8(paper));dr=ImageDraw.Draw(im)
    def txt(s,yy,ht,width,colour,serif=False):
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVu'+('Serif' if serif else 'Sans')+'-Bold.ttf',ht*S*2)
        rect=font.getbbox(s)
        mask=Image.new('L',(rect[2]-rect[0],rect[3]-rect[1]))
        ImageDraw.Draw(mask).text((-rect[0],-rect[1]),s,255,font=font)
        mask=mask.resize((width*S,ht*S),Image.Resampling.LANCZOS)
        im.paste(colour,((240-width)*S//2,int((250+yy)*S)),mask)
    txt('C O L D   P R E S S E D',-140,12,163,(252,229,155))
    txt('ORANGE',-80,49,198,(10,67,47))
    txt('1 0 0 %   J U I C E',-15,16,147,(133,61,14))
    txt('330 mL',16,11,59,(66,74,36),True)
    return cv.resize(np.array(im),(480,1000),interpolation=cv.INTER_AREA).astype('f')
def droplets(c,u,v,mask,n,rng):
    # Minute beads on the package. Each one gathers a bright lower caustic and casts a short shadow.
    h,w=mask.shape
    samples=np.flatnonzero(mask)
    for k in rng.choice(samples,n):
        i,j=divmod(int(k),w)
        R=.55+min(5.,rng.exponential(.86))
        r=int(2*R+2)
        if i<r or j<r or i+r>=h or j+r>=w: continue
        reg=np.s_[i-r:i+r+1,j-r:j+r+1]
        dx=(u[reg]-u[i,j])/R
        dy=(v[reg]-v[i,j])/(R*(.91+.27*rng.uniform()))
        rad=np.hypot(dx,dy)
        ink=1-.48*g((rad-.74)/.32)*sat(.58-dy)-.25*g((rad-1.1)/.27)*sat(dy)
        lit=g((dx-.15)/.61)*g((dy-.53)/.32)
        light=g((dx+.32)/.29)*g((dy+.46)/.22)
        c[reg]=c[reg]*col(ink)+col(lit*87+light*198)
def bottle(sweep=0):
    rng=np.random.default_rng(345)
    u,v=grid(350,760)
    u=u-720;v=v-175
    # PET contours in the image plane
    def profile(z):
        a=sm(-213,-76,z)
        r=149-99*a
        for k,width,d in [(-227,5,4.2),(-211,4,3.3),(-194,4,2.8),(-513,6,5),(-535,5,5),(-588,21,11),(-655,6,5)]:
            r-=d*g((z-k)/width)
        return r
    r=profile(u)
    alpha=sm(-.7,.65,r-abs(v))*sm(.65,-.65,u)
    # screen curvature of grooves, label and seams
    p=u.copy()
    for _ in range(9):
        R=profile(p)
        p=p*.47+.53*(u+.31*np.sqrt(np.maximum(0,R*R-v*v)))
    R=profile(p)
    q=np.clip(v/R,-1,1)
    cs=np.sqrt(sat(1-q*q))
    theta=np.arcsin(q)
    grad=np.gradient(R,axis=1)
    edge=r-abs(v)
    tint=ramp(q,[(-1,65,26,9),(-.92,207,88,2),(-.76,255,139,7),(-.53,255,155,15),(-.19,240,118,0),(.2,224,85,1),(.52,242,106,1),(.85,245,131,5),(.96,169,58,1),(1,63,21,3)])
    tint+=col(noise(rng,u.shape,7)*2.1+noise(rng,u.shape,1)*2+noise(rng,u.shape,33)*3)
    tint+=col(g((u+147)/54)*g((q+.25)/.8))*rgb([9,28,3])
    tint*=col(1-.25*g((p+80)/19)-.18*g((p+245)/4)-.23*g((p+485)/4))
    tint+=col(np.minimum(grad,.4)*(p<-184))*rgb([68,55,8])
    # translucent seams along the silhouette
    glass=ramp(edge,[(0,43,40,34),(1.4,142,151,154),(2.3,194,204,225),(3.9,81,73,56),(5.6,84,36,15),(7,220,146,39),(9,225,111,6)])
    c=mix(glass,tint,sm(6,11,edge))
    lab=sample(label(),(p+485)*2,500+theta*298)
    shade=.89-.17*q-.43*abs(q)**5+.06*g((q+.48)/.35)
    lab=lab*col(shade)+col(.04+.2*q*q)*rgb([44,55,69])
    lab+=col(noise(rng,u.shape,1)*1.65)
    sleeve=sm(.4,-.4,abs(p+365)-120)
    c=mix(c,lab,sleeve)
    c+=col(g((p+245)/1.1)*76)
    # multiple softbox and window reflections
    a=theta+sweep*.128+.62*grad+.012*noise(rng,u.shape,24,8)+.0028*noise(rng,u.shape,3)
    uneven=.62+.25*noise(rng,u.shape,45)+.09*noise(rng,u.shape,6)
    k=((1-sleeve)*.88+.12)
    spec=.43*g((a+.81)/.16)+.13*g((a+.48)/.27)+.18*g((a-1.14)/.16)
    spec+=sm(.026,.014,abs(a+.56))*sm(-400,-350,p)*.86
    spec+=sm(.11,.079,abs(a+.88))*(.58+.36*np.sin(p*.08))
    spec+=sm(.047,.034,abs(a-1.03))*.64*uneven
    spec+=g((a-1.23)/.013)*.86+g((a+1.28)/.057)*.74
    spec+=.42*g((p+153+sweep*12)/48)*g((theta+.46)/.55)
    spec+=.61*g((p+135+sweep*15-24*a)/9)*g((a+.4)/.45)
    spec+=.7*g((p+98+sweep*6-12*a)/2)*g((a+.25)/.62)
    c=mix(c,rgb([252,254,255]),sat(spec*k*sat(uneven+.31))*sm(.9,2,edge))
    c+=col(sat(spec*k-.55)*89)
    c+=col(g((edge-1.8)/.73)*(.32-.22*q))*rgb([122,157,169])
    droplets(c,u,v,(edge>9)&(p<-83)&(p>-590)&(sleeve<.1),620,rng)
    # screw neck, filled right up to the opening
    n=v/50
    z=np.sqrt(sat(1-n*n))
    t=u+15.5*z
    near=sm(-.5,.5,t+74)*sm(.6,-.6,t)
    neck=ramp(n,[(-1,40,36,32),(-.94,217,213,190),(-.89,59,46,31),(-.8,221,124,28),(-.64,255,168,32),(-.2,238,115,12),(.5,216,80,1),(.8,255,146,14),(.92,110,53,6),(.97,204,204,195),(1,47,49,59)])
    neck+=col(g((n+.58)/.11)*125+g((n+.28)/.03)*52+g((n-.77)/.046)*132)
    c=mix(c,neck,near)
    def band(c,x0,rad,width,style,slant=0.):
        nonlocal alpha
        N=v/rad
        C=np.sqrt(sat(1-N*N))
        phase=u-x0+rad*.31*C-slant*np.arcsin(np.clip(N,-1,1))
        if style=='thread':phase+=1.2*np.sin(2*N)
        f=phase/width+.5
        ma=sm(-.65,.5,np.minimum(width*np.minimum(f,1-f),rad-abs(v)))
        if style=='white':
            tone=np.interp(f,[0,.09,.17,.77,.88,1],[60,148,235,226,200,66]).astype('f')
            tone*=.96-.175*N-.51*N**4
            tone+=(np.cos(np.arcsin(np.clip(N,-1,1))*93)*7+noise(rng,u.shape,1)*3)*C
            ink=col(tone)*rgb([1,.989,.94])+rgb([7,7,9])
        else:
            ink=ramp(f,[(0,61,37,14),(.13,85,50,25),(.24,188,148,93),(.36,251,220,161),(.47,242,176,87),(.72,200,93,6),(.83,104,58,27),(1,56,49,39)])
            ink*=col(.87+.14*np.sin(v*.19+u*.13)+.12*np.cos(v*.39)+.14*N)
            ink=mix(ink,rgb([78,92,103]),sm(.75,.99,abs(N))*.85)
            ink+=col((.26+.56*g((N+.65)/.14)+.55*g((N-.74)/.07))*(.36+.63*g((f-.4)/.32)))*rgb([188,222,252])
            ink+=col(g((f-.245)/.045)*115+g((N+.48)/.043)*102+g((N+.17)/.03)*37+g((f-.79)/.05)*61)
            ink+=col(g((abs(v)-rad+1.6)/.83)*149)
        c=mix(c,ink,ma)
        alpha=np.maximum(alpha,ma)
        return c
    c=band(c,-65,62,9,'ring')
    c=band(c,-52,56,16,'white')
    for off in [-40,-27,-14]:c=band(c,off,53.8,9,'thread',3.5)
    # lip with refracted outer and inner edges
    d=np.hypot(u/.321,v)
    inside=ramp(d,[(0,217,81,0),(28,225,87,3),(38,156,56,0),(41,87,32,8),(42,207,155,73),(44,251,210,148),(45,113,87,55),(47,227,223,205),(49,145,155,151),(50,37,42,42)])
    inside+=col(g((v+30)/5)*110+g((v-28)/4)*69+g((d-48)/.84)*85)*col(sm(40,43,d))
    ma=sm(51,49,d)
    c=mix(c,inside,ma);alpha=np.maximum(alpha,ma)
    c=band(c,-3.3,50.6,6.4,'ring')
    return np.dstack((np.clip(c,0,310),alpha)).astype('f')
from math import sin,cos,sqrt,pi,hypot
def smooth(a,b,t):
    z=min(1,max(0,(t-a)/(b-a)))
    return z*z*(3-2*z)
def pose(t):
    k=smooth(-.22,2.18,t)
    q=smooth(3.13,5.37,t)
    return (531+20*k+6*sin(2.27*t)-25*q,
            273+94*k+6*sin(t*2.46)-84*q,
            math.radians(6+17.6*k+1.2*sin(1.88*t)-17*q))
def separation(t):
    # image-space positions, thickness and oscillation of the advancing lobes
    return [(532+124*(t-.16),275+11*t,71*smooth(-.35,1.64,t)**.6,1.86),
            (545+114*(t-1.52),360+62*(t-1.52),61*smooth(1.35,3.28,t)**.59,3.46),
            (550+105*(t-3.21),366+15*(t-3.21),62*smooth(3.12,4.99,t)**.65,5.17)]
def pour(c,t,px,py,angle):
    x0,y0=430,75
    bg=c[y0:700,x0:1280]
    X,Y=grid(*bg.shape[:2])
    X+=x0;Y+=y0
    field=np.full_like(X,-1e5)
    # squared thickness masks support both smooth adhesion and necking
    def bounds(x,y,r):
        return np.s_[max(0,int(y-r-y0)):max(0,int(y+r-y0+1)),max(0,int(x-r-x0)):max(0,int(x+r-x0+1))]
    def join(a,b,k):
        if k<=.01:np.maximum(a,b,out=a)
        else:a[:]=np.maximum(a,b)+(.25/k)*np.maximum(0,k-abs(a-b))**2
    small=[]
    def orb(x,y,r,phase=0,stretch=0,twist=0,rot=0,blend=.68):
        if r<.2:return
        reg=bounds(x,y,r*2.1+12)
        a=X[reg]-x;b=Y[reg]-y
        if stretch or twist:
            u=(a*cos(rot)+b*sin(rot))/r
            v=(-a*sin(rot)+b*cos(rot))/r
            zz=u*u+v*v
            # low order waves running around the projected liquid boundary
            u1=(u+twist*(v*v-.22)*sin(phase))/(1+stretch)
            v1=(v+twist*(u*u-.22)*cos(phase))*(1+stretch*.78)
            curve=(u1*u1+v1*v1)
            ripple=.065*sin(phase-.54)*(u*u-3*v*v)*u+.06*cos(phase*.89)*(v*v-3*u*u)*v
            ripple+=.044*np.sin(u*5.3+phase)*np.cos(v*4.68-phase*.55)+.017*np.cos(u*7.2-v*6+phase*1.35)
            f=(1-curve+min(1,r/31)*ripple/(1+.55*zz))*r*r
        else:
            f=r*r-a*a-b*b
        join(field[reg],f,blend*r*r)
    ca=cos(angle);sa=sin(angle)
    R=35.7+1.5*sin(4*t)+1.2*cos(2*t)
    # meniscus
    orb(px+(2-26*smooth(.43,-.12,t))*ca,py+(2-26*smooth(.43,-.12,t))*sa,R,blend=0)
    lobes=separation(t)
    for i,(bx,by,rad,end) in enumerate(lobes):
        if bx<px-12 or rad<1:continue
        growing=smooth(-12,17,bx-px)
        rad*=growing
        dt=t-end
        a=math.atan2(by-py,bx-px)
        if dt<.36:
            bridge=np.full_like(field,-1e5)
            L=hypot(bx-px,by-py)
            ax=px+3*ca;ay=py+3*sa
            steps=max(3,int(L/1.75))
            pinch=.54+.039*sin(3*i)
            for j in range(steps):
                u=j/steps
                if dt>=0 and abs(u-pinch)<.51*smooth(-.02,.35,dt)**.6: continue
                s=u*(1-u)
                h=35*s*(1-2*u)*cos(4.6*t+i)+16*s*sin(7*u-3*t+i)
                x=ax+(bx-ax)*u-h*sin(a)
                y=ay+(by-ay)*u+h*cos(a)+min(L,185)*s*(1-u)*(sa-sin(a))*.99
                w=R-(10+4*sin(4.9*u+i))*sin(pi*u)+4*sin(12*u-6*t)*sin(pi*u)
                w*=growing
                w*=1-.15*smooth(-1,-.25,dt)
                w*=1-smooth(-.72,.02,dt)**1.6*math.exp(-((u-pinch)/.225)**2)
                if dt>0:w*=smooth(0,.09,abs(u-pinch)-.51*smooth(-.02,.35,dt)**.6)
                if w<.6:continue
                reg=bounds(x,y,w+28)
                join(bridge[reg],w*w-(X[reg]-x)**2-(Y[reg]-y)**2,0)
            join(field,bridge,370)
        phase=4.6*dt+i*1.8
        st=.145*cos((4.3+i*.38)*dt+.12)*math.exp(-.59*max(0,dt))+.04*sin(2.5*dt)+.067*smooth(.12,-.22,dt)
        orb(bx,by,rad,phase,st,.122*cos(3.35*dt)*math.exp(-.37*max(0,dt)),[.12,.58,.25][i]+.43*sin(dt*2.7),.68)
        # Smaller separated parts share the forward drift of the issuing juice
        if i==0:
            parts=[(.69,18,54,-37,22,-25),(1.26,8,65,-8,31,-7),(.94,6,-8,-46,6,-43),
                   (1.28,27,44,45,18,34),(1.57,9,17,54,8,45),(1.67,4,-18,43,-3,49)]
        elif i==1:
            parts=[(2.06,14,43,-12,44,-13),(2.46,8,-24,39,-30,21),
                   (2.52,18,-30,24,-31,14),(2.75,5,41,-20,39,-20)]
        else:
            parts=[(3.87,21,26,-31,24,-64),(4.12,9,37,-24,42,-65),(4.05,6,-8,-41,-8,-92)]
        for birth,size,sx,sy,vx,vy in parts:
            age=t-birth
            if age<0:continue
            off=smooth(0,.54,age)
            xx=bx+sx*off+vx*age;yy=by+sy*off+vy*age
            small.append((xx,yy,size*smooth(0,.42,age),7*t,.138*sin(9*age)*math.exp(-.9*age),.06,math.atan2(vy,vx),1.56))
        if dt>-.27:
            for j,(size,vx,vy) in enumerate([(12,66,-19),(5,94,13),(3,32,-42),(7,48,35)]):
                age=dt+.27
                tx,ty,_=pose(end-.27)
                ex,ey,_,_=separation(end-.27)[i]
                f=.54+.039*sin(3*i)+.054*(j-1)
                xx=tx+(ex-tx)*f+age*(vx-8*i)
                yy=ty+(ey-ty)*f+age*(vy+12*i)+4
                small.append((xx,yy,size*smooth(0,.32,age),t*9,.17*cos(11*age)*math.exp(-age),.04,.5))
    for o in sorted(small,key=lambda item: -item[2]):orb(*o)
    # smooth surface normals on the liquid
    f=blur(np.maximum(field,-2100),.85)
    fy,fx=np.gradient(f)
    mask=f>-260
    x=X[mask];y=Y[mask]
    nx=-.5*fx[mask];ny=-.5*fy[mask]
    d=f[mask]
    nz=np.sqrt(np.maximum(d,0))
    l=np.sqrt(nx*nx+ny*ny+nz*nz+.001)
    alpha=sat(.5+d/(2.1*l+.1))
    nx/=l;ny/=l;nz/=l
    # opening occludes the back of the emerging liquid
    u=(x-px)*ca+(y-py)*sa
    v=-(x-px)*sa+(y-py)*ca
    alpha*=sm(-1,1,u+12.45*np.sqrt(sat(1-(v/40.3)**2))+sm(39,52,abs(v))*45)
    alpha*=sm(-25,-15,u)
    # reflected window, lamp panels, and diffuse light through the juice
    top=ny*.84+nx*.55
    edge=(1-nz)
    fine=np.sin(x*.68+y*.26-4*t)*np.sin(.74*y-.15*x+6*t)
    dens=sm(0,55,np.sqrt(np.maximum(d,0)))
    juice=rgb([251,117,5])+col(.4*nx-.84*ny-.27*nz)*rgb([26,49,13])
    juice+=col(1-dens)*rgb([2,20,5])
    juice+=col(g((top-.77)/.24)*g((nz-.51)/.39))*rgb([20,61,5])
    juice+=col(g((ny-.75)/.24)*g((nz-.48)/.29))*rgb([30,47,15])
    juice-=col(g((nz-.27)/.19)*sat(.5-.68*ny))*rgb([73,76,14])
    juice+=col(g((nz-.37)/.093)*sat(.6+nx*.98))*rgb([18,35,9])
    juice*=col(1-.55*edge**5)
    juice+=col(fine*1.42)
    juice-=col(dens)*rgb([10,11,4])
    juice+=col(g((nz-.64)/.24)*sm(.2,.85,ny))*rgb([10,19,1])
    # flecks and tiny air bubbles advected in the rolling droplets
    for j,(bx,by,rad,end) in enumerate(lobes):
        sel=(abs(x-bx)<rad*1.25)&(abs(y-by)<rad*1.25)
        if rad<11 or not sel.any():continue
        theta=.38*t+1.83*j+.18*sin(4*(t-end))
        fx=(x[sel]-bx)*cos(theta)+(y[sel]-by)*sin(theta)
        fy=(y[sel]-by)*cos(theta)-(x[sel]-bx)*sin(theta)
        n=pulpmap
        tx=fx+130+6*nx[sel]+3*np.sin(.09*fy-1.9*t)
        ty=fy+124+6*ny[sel]+3*np.cos(.09*fx+1.73*t)
        cloudy=sample(n,tx[:,None].reshape(-1,1)[:30000],ty[:,None].reshape(-1,1)[:30000]).ravel()
        val=sm(rad*1.16,rad*.72,np.hypot(fx,fy))*sm(.05,.57,nz[sel])*smooth(10,32,rad)
        juice[sel]+=col(cloudy*val)*rgb([.82,1.,.92])
    juice*=col(.72+.28*sm(-16,36,u))
    # sharp studio streaks and softer sky reflections on the convex surface
    rx=nx*nz*2;ry=ny*nz*2;rz=2*nz*nz-1
    rx+=.081*np.sin(x*.008+t*.24)+.022*np.cos(y*.12+x*.041-4.3*t)
    ry+=.043*np.sin(x*.015+y*.01)+.015*np.sin(y*.114-x*.064+4.3*t)
    def rect(cx,cy,w,h,sl,soft):
        a=rx-cx; b=ry-cy
        return sm(1+soft,1-soft,((abs(a+sl*b)/w)**6+(abs(b-sl*a)/h)**6)**(1/6))
    A=sm(.05,.33,rz)
    sky=g((rx-.62)/.44)*g((ry+.55)/.35)*sm(-.31,.38,rz)
    spec=sky*.36+rect(-.48,-.63,.32,.084,-.22,.18)*A*1.12
    spec+=rect(-.475,-.477,.315,.014,-.22,.23)*A*.55
    spec+=rect(.53,-.48,.067,.243,.31,.23)*A*.89
    spec+=rect(.676,-.434,.028,.182,.31,.23)*A*.67
    spec+=g((rx+.465)/.33)*g((ry+.641)/.19)*A*.34
    spec+=rect(.51,.36,.182,.022,-.28,.25)*A*.32
    spec+=g((nz-.19)/.08)*(.1+.68*sat(-nx*ny*2+.2))+.26*edge**4
    spec+=sm(.205,.12,abs(ny+.47))*g((nz-.36)/.16)*sm(.45,.88,-nx)*.79
    spec+=g((nz-.32)/.07)*sm(.41,.81,-ny)*.65
    juice=mix(juice,rgb([255,253,249]),sat(spec))
    juice+=col(np.maximum(spec-.7,0)*134)
    bg[mask]=mix(bg[mask],juice,alpha)
def setup():
    global back,flask,xx,yy,falloff,grain,pulpmap
    rng=np.random.default_rng(54)
    pulpmap=noise(rng,(256,256),1.1)*3.1+noise(rng,(256,256),4.2)*2.6
    for _ in range(440):
        u,v=rng.integers(8,248,2)
        r=min(3.6,.65+rng.exponential(.67))
        a,b=grid(13,13)
        a=(a-6)/r;b=(b-6)/r
        q=np.hypot(a,b)
        pulpmap[v-6:v+7,u-6:u+7]+=(-48*g((q-.76)/.26)+76*g((a+.29)/.36)*g((b+.47)/.24)+55*g((a-.25)/.51)*g((b-.38)/.35))*rng.uniform(.46,1.26)
    back=cabin()
    flask=[bottle(k/3-1) for k in range(7)]
    xx,yy=grid(720,1280)
    falloff=col(1-.24*((xx-630)**2+(yy-350)**2)/(640**2+360**2))
    grain=np.random.default_rng(73).normal(size=xx.shape).astype('f')
def frame(i):
    t=i/24
    dx=8*sin(1.1*t)+t*1.4;dy=-7*cos(t*1.3)+2*sin(2.71*t)
    angle=.009*sin(1.24*t)
    px,py,a=pose(t)
    c=sample(back,xx+44+dx+(yy-360)*angle,yy+44+dy-(xx-640)*angle)*.895
    px-=dx*.67;py-=dy*.7
    a+=angle
    U=xx[:500,:640]-px;V=yy[:500,:640]-py
    u=U*cos(a)+V*sin(a)
    v=V*cos(a)-U*sin(a)
    pos=3+2.8*sin(1.6*t-.99)
    idx=int(pos)
    layer=cv.addWeighted(flask[idx],1-(pos-idx),flask[idx+1],pos-idx,0)
    layer=sample(layer,u+720,v+175)
    layer[:,:,3]*=((abs(v)<171)&(u<32))
    c[:500,:640]=mix(c[:500,:640],layer[:,:,:3],layer[:,:,3])
    pour(c,t,px,py,a)
    c=blur(c,.65)
    c+=.12*cv.resize(blur(np.maximum(cv.resize(c,(320,180),interpolation=cv.INTER_AREA)-175,0),2.7),(1280,720))
    c*=falloff
    c=rgb([4,5,6])+c*rgb([.999,.991,.985])
    c+=col(grain*.66+np.random.default_rng(170+i).standard_normal(xx.shape,dtype='f')*1.24)
    return u8(c)
if __name__=='__main__':
    setup()
    seq=[]
    for j in range(120):
        seq.append(frame(j))
        if j%12==0: print('Frame',j,flush=True)
    artifact_io.save(seq,D)
