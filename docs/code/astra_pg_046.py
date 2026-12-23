import numpy as np
import cv2
from pathlib import Path
import artifact_io
import shutil, subprocess
cv2.setNumThreads(1)
root=Path(__file__).resolve().parent
W,H=1280,720
X=np.arange(W,dtype=np.float32)[None,:]
Y=np.arange(H,dtype=np.float32)[:,None]
rng=np.random.default_rng(107)
pi=np.pi
sin,cos,sqrt,exp=np.sin,np.cos,np.sqrt,np.exp
def sat(x):
    return np.clip(x,0.,1.)
def smooth(x):
    z=sat(x)
    return z*z*(3.-2.*z)
def step(x,s=1.):
    return smooth(.5+x/s)
def bell(x):
    return exp(-x*x)
def band(x,a,b,s=1):
    return step(x-a,s)*step(b-x,s)
def col(c):
    return np.asarray(c,dtype='f')
def c3(a):
    return np.asarray(a,dtype='f')[...,None]
def light(a,c):
    return c3(a)*col(c)
def mix(img,tint,alpha):
    return img+c3(alpha)*(col(tint)-img)
def noise(w,h,sz=(H,W),r=rng):
    return cv2.resize(r.standard_normal((h,w),dtype='f'),(sz[1],sz[0]),interpolation=cv2.INTER_CUBIC)
def blur(img,s):
    return cv2.GaussianBlur(img,(0,0),s)
fine=noise(W,H)
mottle=noise(102,65)
slow=noise(17,12)
# Dim, out-of-focus room and highlights
def backdrop():
    x,y=X,Y
    bg=col([7,10,15])+light(bell((x-655)/540)*bell((y-195)/350),[13,21,28])
    bg+=light(bell((x-389)/92)*bell((y-260)/370),[9,17,22])
    bg+=light(bell((x-1085)/124)*bell((y-105)/285),[8,15,21])
    bg+=light(bell((x-134)/164)*bell((y-86)/173),[19,12,7])
    bg+=light(noise(22,3)+slow*.38,[2.3,2.6,3])
    for a,b,r,c in [(1118,139,44,[30,19,9]),(1232,135,45,[70,45,21]),(1211,244,28,[20,15,9]),(104,84,32,[38,21,8]),(201,84,30,[12,7,4]),(424,362,24,[5,13,17]),(11,107,36,[12,9,4]),(1159,143,38,[8,6,4])]:
        dist=np.hypot(x-a,y-b)/r
        bg+=light(.43*bell(dist*.67)+.58*step(1-dist,.44)+.12*bell((dist-.89)/.14),c)
    return bg
def worktop(bg):
    x,y=X,Y
    grainy=y+.047*x+slow*1.1+4.5*sin(x*.004+y*.045)+1.8*sin(y*.11+x*.002)
    t1=noise(6,481)
    t2=noise(31,670)
    t3=noise(7,99)
    grain=cv2.remap(2*t1+t2+3*t3,X+Y*0,grainy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    grain+=1.5*sin(grainy*1.8+noise(10,40)*3)+fine*1.55
    wood=col([32,26,24])+light(grain,[1.15,.93,.8])
    wood+=light(bell((x-1040)/380)*bell((y-482)/168),[45,58,69])
    wood+=light(bell((x-290)/163)*bell((y-480)/124),[15,23,30])
    wood+=light(bell((x-1191)/102)*bell((y-508)/180),[38,24,12])
    wood+=light(bell((x-80)/176)*bell((y-535)/190),[23,12,3])
    wood+=light(bell((x-946)/271)*bell((y-700)/145),[20,14,11])
    for a in (508,606,738):
        d=y-a+x*.047+.3*mottle
        wood*=c3(1-.55*bell(d/1.7)+.2*bell((d-2.)/1.2))
    for s,yy,sz in [(10,452,72),(5,505,64),(2,557,80),(.8,665,106)]:
        wood=mix(wood,blur(wood,s),step(yy-y,sz) if s==.8 else step(yy-y,sz)*.97)
    # reflection and cast shadow
    dx=x-758
    wood*=c3(1-.72*bell((x-531)/385)*bell((y-594)/63)-.22*bell(dx/259)*bell((y-599)/112))
    reflection=step(y-622,32)*step(195-abs(dx)+grain*1.0,66)*(.88+.12*noise(12,127))
    wood+=light(reflection*step(y-659,51),[37,40,43])
    for a,i,w in [(180,35,8),(149,50,12),(-164,31,18),(-185,41,6),(84,16,23)]:
        wood+=light(bell((dx-a+grain)/w)*step(y-618,32)*bell((y-623)/66)*i,[.9,1,1.08])
    sh=np.hypot(dx/209,(y-595)/59)
    wood*=c3(1-.87*step(1.025-sh,.09)-.095*bell((sh-1.02)/.18))
    return mix(bg,wood,step(y-423,54))
# Projected edges of a tapered drinking glass
C=758.
dx=X-C
A=abs(dx)
def curve(y0,rx,ry,warp=0):
    py=Y-y0-warp
    rad=np.maximum(.01,np.hypot(dx/rx,py/ry))
    return (rad-1)*np.minimum(rx,ry*rad/np.maximum(.02,np.hypot(dx*ry/rx**2,py/ry)))
wav=.38*sin(Y*.043+X*.08)+.29*sin(X*.127+Y*.015)+.20*slow
R=243.-.073*(Y-95)
D=R-A+wav*.36
rim=curve(95,243,40,wav*.20)
base=curve(590,207,58,.53*wav)
outer=np.where(Y<95,-rim,np.where(Y<590,D,-base))
glass=step(outer,1.7)
def vessel(bg):
    # background through empty part, internal reflections
    a=dx/R
    b=abs(a)
    edge=D+wav*.75
    rack=sin(7*a+1)
    shell=col([14,21,28])+light(.5+.5*rack,[11,12,14])
    shell=shell+light(slow*.8+bell((a+.44)/.13)*6,[1,1,1.4])
    shell+=light(bell((a-.55)/.18)*bell((Y-86)/125),[19,27,33])
    shell+=light(bell((a+.725)/.06),[12,11,8])
    shell*=c3(1-.6*bell((a+.59)/.08)-.6*bell((a-.74)/.05))
    shell+=light(bell((a-.39)/.012)*step(132-Y,35),[12,16,19])
    # back wall of lip
    shell+=light(bell((rim+6)/4)*step(95-Y,12),[20,25,28])
    shell*=c3(1-.8*bell((rim+3)/2.2)*step(95-Y,10))
    for u,s1,s2,p in [(-.92,.024,10,65),(-.86,.013,52,26),(-.30,.009,18,17),(.891,.03,41,87),(.81,.008,18,30),(.945,.006,24,120)]:
        shell+=light(bell((a-u+wav*.003)/s1)*step(153-Y,s2)*p,[.78,.89,.99])
    # thick polished heel, slivers of refracted table and milk
    Xn=dx/206
    q=Y-590.-58*sqrt(sat(1-Xn**2))-.6*wav
    cr=sin(X*.046+3)+.32*sin(X*.213)+.52*slow+.21*sin(.62*X)
    f=q+cr*.92+wav*2.2
    foot=col([13,16,21])+light(1+cr*.35,[9,11,12])
    foot+=light(bell((f+23-6*cos(Xn*4))/8)*(1+.21*cr),[55,58,56])
    foot+=light(bell((f+31-7*cos(Xn*5))/4)*(1+.2*cr),[62,64,59])
    foot+=light(bell((f+16)/2)*(.6+.38*sin(.05*X)),[58,64,64])
    foot+=light(bell((f+10)/1.9)*(.9+.3*cr),[32,38,38])
    foot+=light(bell((q+4+.5*cr)/1.5),[103,109,107])
    foot+=light(bell((q+1.6)/.64),[67,71,71])
    foot*=c3(.98-.7*bell((q+7)/1.7)-.53*bell((q+1)/1.1))
    for u in [-1,1]:
        fx=dx*u
        for p,w,v in [(189,4,144),(183,1.3,170),(174,8,43),(162,4,42),(143,2,104),(91,9,25)]:
            foot+=light(bell((fx-p+.5*cr+wav*2+sin(Y*.18+u)*3+.13*(q+20))/w)*step(-q-4,6)*v,[.88,.99,1.06])
    foot+=light(bell((q+41+wav)/4.1),[52,52,47])
    shell=mix(shell,foot,step(Y-540,35))
    # cool and warm glints in the vertically curving side walls
    shell*=c3(1-.79*bell((edge-5)/2.4))
    shell+=light(bell((edge-2.1)/1.06)*(1+.14*slow),[85,96,105])
    shell+=light(bell((edge-7)/1.14),[73,84,93])
    shell+=light(bell((edge-10+.45*wav)/1.28)*step(Y-151,18),[108,106,98])
    shell+=light(bell((edge-14)/2.8)*step(Y-148,22),[112,114,113])
    shell+=light(bell((edge-17)/2.1),[26,29,31])
    return mix(bg,shell,glass)
mt=curve(193,226,44,wav*.32)
mb=curve(550,195,52,1.3*wav)
side=R-11.5-A+.52*wav+.42*sin(.021*Y)
dm=np.where(Y<193,-mt,np.where(Y<550,side,-mb))
milk=step(dm,2.5)
def dairy(img):
    a=dx/(R-11.5)
    b=abs(a)
    t=(Y-185)/414
    # broad key and cool bounce, creamy subsurface falloff
    v=178+30*a+17*bell((a-.40)/.52)-37*t+11*bell((t-.04)/.37)
    v=v-23*a**4-16*bell((a+.83)/.13)+16*bell((a-.90)/.1)
    v+=16*bell((side-7)/5)-10*bell((side-2.3)/2)
    v+=.86*slow+.42*mottle+.64*fine
    v+=18*bell((mb+5)/4.6)*step(Y-551,16)-23*bell((mb+.2)/2.9)*step(Y-550,16)
    body=light(v,[1,.978,.923])+light(bell((a+.85)/.63),[-7,2,16])
    body+=light(bell((mb+16+3*wav)/8)*step(Y-564,20),[5,5,4])
    # glossy surface and meniscus
    surface=light(221+13*a+6*bell((Y-169)/26)+.38*fine+.38*mottle,[1,.981,.932])
    surface+=light(bell((a-.57)/.15)*bell((Y-175)/12),[18,19,23])
    surface-=light(bell((mt+3.3)/2.1),[19,18,14])
    surface+=light(bell((mt+1.2)/1.2),[28,27,26])
    surface-=light(bell((mt+7)/4)*step(192-Y,13),[6,7,6])
    body=mix(body,surface,step(-mt,3.5))
    body+=light(bell((mt-1)/1.6)*step(Y-192,6),[14,15,15])
    body-=light(bell((mt-4)/4.6)*step(Y-192,6),[9,10,10])
    img=mix(img,body,milk)
    # reflected pale strip along the far wall
    img+=light(bell((mt-2.6)/2.1)*step(192-Y,10)*glass,[62,63,62])
    img+=light(bell((mt-7.7)/3.3)*step(192-Y,10)*glass,[20,21,21])
    # clusters of tiny bubbles
    for center,n,size in [(3.65,74,.29),(4.24,34,.16),(5.32,95,.28),(5.94,40,.1),(.72,38,.16),(2.37,74,.38),(1.58,19,.18),(4.79,18,.08)]:
        for j in range(n):
            theta=rng.normal(center,size)
            rad= min(4.5,.57+rng.exponential(.97))
            k=1-(.018+rad/78+rng.exponential(.037))
            px=C+226*k*cos(theta)
            py=193+44*k*sin(theta)
            patch=(slice(int(py)-9,int(py)+10),slice(int(px)-9,int(px)+10))
            xx=(X[:,patch[1]]-px)
            yy=(Y[patch[0]]-py)
            rb=np.hypot(xx,yy*1.58)
            img[patch]+=light(-.85*bell((rb-rad)/.69)-.32*bell(rb/rad)+1.65*bell((xx+.33*rad)/(.36*rad+.34))*bell((yy+.31*rad)/(.19*rad+.37))+.67*bell((rb-rad-1)/.63)*step(yy),[37,36,34])
    return img
def specular(img):
    # long reflections from diffusion panels and flags
    a=dx/R+wav*.0013
    yy=Y+wav*3
    fade=step(608-Y-30*a**6,31)*step(Y-86,15)
    left=-a+.013*sin(Y*.006+.9)
    right=a+.012*sin(Y*.008)
    key=band(right,.726,.828,.011)*(.47+.28*step(339-yy,12)+.16*step(490-yy,8))
    key+=band(right,.705,.72,.009)*.45+bell((right-.786)/.066)*.18
    key*=.72+.28*step(yy-132,9)
    key+=.22*band(right,.570,.62,.015)*step(255-yy,5)
    key+=.53*bell((right-.927)/.019)+.66*bell((right-.951)/.006)+.29*bell((right-.976)/.006)
    key+=.18*band(left,.748,.871,.02)+.44*band(left,.843,.865,.007)
    key+=.22*band(left,.751,.782,.005)*step(355-yy,8)
    key+=.38*bell((left-.902)/.012)+.75*bell((left-.949)/.012)
    key+=.3*bell((left-.974)/.003)
    key+=.048*band(a,-.58,-.265,.05)*step(410-yy,45)
    key+=.11*bell((left-.684)/.013)*step(370-yy,12)
    key+=.029*bell((right-.43)/.18)
    img=mix(img,[250,255,255],sat(key*fade*glass*.735))
    img+=light(key*fade*glass*step(Y-165,50),[16,18,22])
    img+=light(bell((left-.932)/.006)*fade,[51,43,34])
    # multiple sharp and soft reflections in rolled edge
    gl=.34+.25*sin(X*.027+.5)+.12*sin(X*.061)+.06*crinkle
    gl+=.9*bell((a+.74)/.16)+1*bell((a-.65)/.21)+.6*bell((a-.93)/.062)
    fr=step(Y-95,22)
    g=gl*fr+(1-fr)*(.51+.24*sin(X*.042+2)+.7*bell((a+.48)/.13)+.9*bell((a-.46)/.19))
    d=rim+.16*wav
    img=mix(img,[9,13,16],band(d,-5.7,.23,1.4)*.9)
    img+=light(g*(bell((d+.63)/.93)+.71*bell((d+4.8)/1.0)),[197,209,218])
    img+=light((.8+gl*.41)*bell((d+2.6)/1.8),[43,50,54])
    img+=light(g*bell((d+1.4)/1.45)*step(abs(a)-.68,.28),[85,83,79])
    img+=light(g*bell((d+8)/1.06)*fr,[22,24,25])
    return img
crinkle=noise(120,6)
def compose():
    img=specular(dairy(vessel(worktop(backdrop()))))
    # small flecks on polished glass
    for i in range(430):
        x=int(rng.uniform(541,975));y=int(rng.uniform(112,576))
        if outer[y,x]<8:continue
        sl=(slice(y-5,y+6),slice(x-5,x+6))
        u,v=X[:,sl[1]]-x,Y[sl[0]]-y
        k=.34+min(rng.exponential(.42),1.6)
        img[sl]+=light((bell((u/k)**1)*bell((v+.41)/k)-.91*bell((u-.5)/k)*bell((v-.66)/k))*rng.uniform(.14,1)*(.32+abs(x-C)/285),[33,34,36])
    return img
# pointer, dark anodized aluminum with textured grip, lens and shiny machined trim
def pointer(img,px,py,m,t):
    win=(slice(max(int(py-m*px)-60,0),min(int(py)+75,H)),slice(0,int(px)+30))
    x,y=X[:,win[1]]-px,Y[win[0]]-py
    c=1/sqrt(1+m*m)
    u=(-x-m*y)*c
    v=(y-m*x)*c
    roll=1.2*sin(t*1.6)+.6*sin(t*3.4)
    # projection of the front face and rings
    r=29.3+3.5*step(u-68,3)-1.8*step(u-147,2)
    edge=sqrt(sat(1-(v/r)**2))
    z=u+6.8*edge
    a=np.arcsin(np.clip(v/r,-1,1))
    theta=a-m*.33
    profile=16.+19*bell((theta+.44)/.52)+33*bell((theta+.63)/.12)+13*bell((theta+.94)/.21)+6*bell((theta-.79)/.19)-9*bell((theta-.28)/.41)+24*bell((theta+1.24)/.13)
    stripe=bell((theta+.64)/.067)*band(z,4,66,2)
    grip=band(z,74,142,1.5)
    grooves=.5+.5*cos(z*1.72)
    diamond=sin(1.61*z+1.62*(r*a+roll))*sin(1.61*z-1.62*(r*a+roll))
    al=profile*(1-.19*grip+grip*diamond*.72*step(edge-.48,.34))
    al+=stripe*33+bell((theta-.88)/.066)*13
    al*=1-.26*band(z,14,38,1)*grooves
    al+=12*bell((v-r+1.8)/.92)+10*bell((v+r-1.5)/1.13)
    for p in [2.8,10,42,45.7,62,66,71,145,150,155,215]:
        al=al*(1-.76*bell((z-p)/1.23))+bell((z-p-1.2)/.85)*profile*.5
    al+=fine[win]*1.85+1.2*sin(r*a*5)
    metal=light(al,[.86,.95,1.06])
    chrome=band(z,48,55,1)+band(z,151,153.5,1)
    reflect=32+189*bell((theta+.63)/.31)+85*bell((theta+1.22)/.16)+74*bell((theta-.62)/.38)+82*bell((theta-.92)/.14)
    metal=mix(metal,light(reflect+4*fine[win],[.97,.99,1]),chrome)
    # front-facing bevel and opening
    er=np.hypot(v,u*4.32)
    front=step(29.5-er,2)
    face=9+40*bell((er-27.6)/1.5)+32*bell((er-21)/1.6)+14*bell((er-24)/2.3)+4*sin(er*1.8)
    metal=mix(metal,light(face,[.85,.95,1.03]),front)
    metal+=light(bell((er-12)/1.7)*front,[29,39,33])
    metal+=light(bell((er-26.8)/1.1)*front*step(-v,7),[43,62,65])
    inside=step(r-abs(v),1.5)*step(u,1.3)
    alpha=np.maximum(front,inside)
    img[win]=mix(img[win],metal,alpha)
    return img
def pose(t):
    # hand motion and small, fast fluctuations in aim
    p=.5+.5*sin(2*pi*(t+.32)/3.47)
    p+=.035*sin(5.3*t+.4)+.032*sin(3.84*t-1)+.004*sin(17*t)+.0023*sin(47*t)
    px=252+18*sin(2.05*t-.65)+9*cos(3.81*t)+1.3*sin(t*9.4)+.33*cos(31*t)
    py=193+148*p+7*sin(3.7*t)+.48*cos(27*t)
    m=.057+.28*p+.033*sin(2.3*t+2)+.0024*cos(29*t)+.0019*sin(41*t)
    return px,py,m
speck=noise(W,H)
speck2=noise(699,423)
mist=noise(23,18)
dust=rng.uniform(0,1,(110,5))
def beam(img,px,py,m,t):
    # screen-space light distribution relative to the air path and entry point
    hit=(C-243+.073*(py-95-m*px))/(1-.073*m)
    spot=hit+31+8*sin(2.7*t)+3*sin(4.2*t)
    sy=py+m*(spot-px)
    win=(slice(0,H),slice(106,1110))
    x,y=X[:,win[1]],Y
    u=x-spot
    v=y-sy
    far=np.maximum(u,0)
    perp=v-u*m
    r2=u*u+v*v
    rr=sqrt(r2)
    laser=band(x,px,hit+2,2)
    # single scattering in the air, atmospheric glow, illuminated motes
    intensity=(1+mist[win]*.13+.085*sin(.05*x+t*2)+.095*mottle[win])
    gas=laser*(.105*bell(perp/4.2)+.063*bell(perp/11)+.025*bell(perp/27))*intensity
    gas+=laser*bell(perp/1.33)*(.74+.076*intensity+.052*speck[win])
    center=laser*(.79*bell(perp/.91)+.14*bell(perp/1.61))
    for i in dust:
        xx=230+i[0]*334+sin(i[0]*30+t)*9
        yy=169+i[1]*300+t*(i[2]-.27)*13
        dis=yy-py-m*(xx-px)
        if abs(dis)>25 or xx>hit or xx<px:continue
        patch=(slice(int(yy)-6,int(yy)+7),slice(int(xx)-112,int(xx)-99))
        p=1+1.35*i[4]
        gas[patch]+=(.03+.48*i[3])*bell(dis/11)*bell((x[:,patch[1]]-xx)/p)*bell((y[patch[0]]-yy)/p)
    # bright aperture, light reflected in glass
    pr2=(x-px)**2+(y-py)**2
    gas+=.75*exp(-pr2/84)+.33*exp(-pr2/440)+.131*exp(-pr2/2300)
    center+=1.18*exp(-pr2/27)
    cover=glass[win]
    fluid=milk[win]
    ds=D[win]
    same_side=step(737-x,134)
    div=perp+.25*m*(x-hit)
    gas+=band(x,hit-1,spot,2)*(.97*bell(div/3.4)+.47*bell(div/8))
    center+=band(x,hit-1,spot,2)*(.97*bell(div/1.74)+.41*bell(div/4.1))
    gas+=cover*(.11+.89*same_side)*(.77*bell((ds-2)/2.1)+.55*bell((ds-8)/2.6)+.32*bell((ds-16)/4))*bell(div/67)
    center+=.84*bell((x-hit-2)/3)*bell(perp/11)
    # falling diffuse light and a progressively spreading forward lobe
    core=div+(.085*m+.036)*far-.27*m*(spot-hit)
    atten=exp(-far/106)
    lobe=bell(core/(6+.120*far))
    scatter=exp(-rr/79)
    scatter*=1+.043*mist[win]+.023*mottle[win]
    g1=bell(core/(14+.33*far))
    forward=(1.17*lobe+.51*g1)*atten*step(u+9,19)
    # speckled folds of scattered light around bright waist
    az=np.arctan2(core,u+8)
    filaments=(.22*sin(19*az+.073*rr+t)+.21*sin(36*az-.029*rr+1.4*t)+.27*sin(11*az+1.8*t+.023*rr)+.26*sin(57*az-.041*rr-.7*t))
    glint=1+.31*filaments+.052*mottle[win]+.034*slow[win]
    finegrain=(.63*speck[win]+.65*speck2[win]+.57*noise(974,655,(H,1004)))
    light_in=(1.05*scatter+forward*glint+.45*exp(-r2/1400))
    light_in*=np.maximum(.27,1+.153*finegrain+.095*filaments)
    # arcing reflected lines of light dispersed by the curved glass
    caustic=0.
    for a,b,h,p,w in [(.29,-.00069,6,.177,2.3),(-.27,.00074,-6,.21,2.1),(-.13,.00053,-4,.215,1.9),(.42,-.00063,9,.111,3.8),(-.57,.0012,-5,.115,3.4)]:
        stripe=core-h-(a+sin(t*3.1+6*a)*.038+b*far)*far
        caustic=caustic+p*bell(stripe/(w+.027*far))*exp(-far/120)*step(u,7)
    caustic+=.36*bell((ds-33-.0018*v**2)/3.9)*bell(v/69)
    caustic+=.21*bell((ds-47-.0023*v**2)/3)*bell(v/75)
    caustic*=same_side*(1+.21*finegrain+.16*mottle[win])
    surface=step(-mt[win],6)
    light_in*=1-.34*surface
    light_in+=.84*caustic+.38*bell((mt[win]+1)/3.1)*exp(-rr/126)
    gas+=light_in*fluid+.37*scatter*cover
    gas+=.38*exp(-r2/3300)+.10*exp(-r2/25500)
    center+=.92*exp(-r2/122)+.31*exp(-r2/450)+.12*exp(-r2/1380)
    center+=.165*forward*atten*fluid*glint
    # A narrow contribution at the entry broadens and disappears in the milk
    glimmer=(1+.19*finegrain+.16*filaments+.09*mottle[win])
    shaft=bell(core/(2.65+.044*far))*exp(-far/98)*step(u,7)
    center+=fluid*(.66*shaft*glimmer+.14*caustic+.083*g1*atten*glimmer*step(u,12))
    center+=.16*bell((mt[win]+1.5)/1.6)*exp(-rr/77)*fluid
    gas+=.35*bell((rim[win]+2.1)/2.2)*exp(-rr/113)
    gas+=.22*bell((base[win]+10)/6.1)*exp(-rr/101)*cover
    gas+=.072*bell((ds-17)/7)*bell(v/164)*cover*same_side
    # halo around the strongest speculars
    gas+=.14*bell(perp/2.3)*bell(u/110)+.042*bell(v/4.8)*bell(u/228)
    gas+=.097*bell((u+.06*v)/3)*bell(v/133)
    center+=.24*same_side*bell((ds-14)/3.4)*bell(div/23)
    # faint return on the tabletop, with contact shadow
    pool=bell((x-488)/185)*bell((y-586)/88)*step(y-416,50)*(1-.82*bell((y-599)/35))*(1-cover)*(.035+.22*exp((sy-460)/100))
    gas+=pool*(1+.1*mottle[win])
    # green response, slight cyan fringe and highlight clipping
    im=img[win]
    g=gas*(1+.009*sin(t*18))
    bright=sat(center)*237
    veil=(1-exp(-g*1.05))*fluid
    im[:,:,0]=im[:,:,0]*(1-.89*veil)+g*8+bright
    im[:,:,1]+=g*175+bright
    im[:,:,2]=im[:,:,2]*(1-.69*veil)+g*23+bright
    return img
def make_frame(i,scene):
    t=i/24
    px,py,m=pose(t)
    img=beam(pointer(scene.copy(),px,py,m,t),px,py,m,t)
    # lens softness and a subtle fixed vignette
    img=blur(np.minimum(img,287),.618)
    img*=c3(fall)
    img+=c3(rng.standard_normal((H,W),dtype='f')*1.17+fine*.47+.48)
    return np.clip(img,0,255).astype('uint8')
fall=1-.24*((X-661)**2/(788**2)+(Y-344)**2/(605**2))**1.55
def main():
    scene=compose()
    frames=np.empty((120,H,W,3),np.uint8)
    for i in range(120):
        frames[i]=make_frame(i,scene)
        if i%24==0:print('Frame',i,flush=True)
    print("Saving RGB frames",flush=True)
    artifact_io.save(frames,root)
    # Convenience playback copy of the RGB sequence
    if shutil.which("ffmpeg"):
        cmd=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo",
             "-pix_fmt","rgb24","-s","1280x720","-framerate","24","-i","pipe:0",
             "-an","-c:v","libx264","-preset","veryfast","-crf","14","-threads","2",
             "-pix_fmt","yuv420p","-movflags","+faststart",str(root/"laser_milk.mp4")]
        subprocess.run(cmd,input=memoryview(frames).cast("B"),check=True)
if __name__=='__main__':main()
