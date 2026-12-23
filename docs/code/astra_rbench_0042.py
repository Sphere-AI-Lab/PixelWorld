"""Generate the five second tabletop manipulation sequence from the still."""
from pathlib import Path
import math
import numpy as np
import cv2
from PIL import Image
import artifact_io
root=Path(__file__).resolve().parent
first=np.asarray(Image.open(root/'first_frame.png').convert('RGB').resize((1280,720),Image.Resampling.LANCZOS))
cv2.setNumThreads(2)
F=np.float32
V=lambda x,y: np.array([x,y],F)
W,H=1280,720
Y,X=np.mgrid[:H,:W].astype(F)
def rot(deg):
    c=math.cos(math.radians(deg)); s=math.sin(math.radians(deg))
    return np.array([[c,-s],[s,c]],F)
def smooth(t):
    a=np.clip(t,0.,1.)
    return a*a*(3-2*a)
def step(t,a,b):return smooth((t-a)/(b-a))
def blur(a,r):return cv2.GaussianBlur(a,(0,0),r)
def poly(sz,p,offset=(0,0),soft=0.85):
    k=3
    im=np.zeros((sz[0]*k,sz[1]*k),np.uint8)
    cv2.fillPoly(im,[np.rint((np.array(p)-offset)*k+1).astype('int32')],255)
    return blur(cv2.resize(im,sz[::-1],interpolation=cv2.INTER_AREA).astype(F)/255,soft)
def compose(a,b,m):
    return a+(b-a)*m[...,None]

# Remove the arm and its cast shadows, retaining the camera texture.
def make_plate():
    plate=first.astype(F)
    h=Y-(255.7-.0386*X)
    floor_g=77.8+1.1*np.sin(.051*Y)+.006*(X-765)+2*step(Y,147,218)
    floor_g-=4*step(X,913,974)*step(Y,130,0)
    back=np.stack([floor_g-16.7,floor_g,floor_g-1.2],2)
    erase=poly((H,W),[(770,-1),(938,-1),(964,34),(997,34),(1039,76),(1033,126),(989,158),(970,182),(978,232),(750,237),(696,190),(687,180),(697,147),(735,108),(770,107),(793,124),(838,102)],soft=3)
    erase=np.maximum(erase,poly((H,W),[(679,155),(701,119),(750,99),(837,121),(970,101),(982,272),(752,294),(702,203),(694,188)],soft=1.4))
    # The end of the rear mounting bracket continues under the wrist.
    mount=poly((H,W),[(688,174),(716,213),(735,231),(696,234),(693,195)],soft=1.6)
    back=compose(back,np.stack((floor_g-41,floor_g-14,floor_g-7),2),mount)
    # Interpolated diffuse component of the tabletop.
    xx=[550,620,700,795,900,985,1095,1160]
    yy=[-5,0,18,43,85,136,200,252,310,355,400,450,490]
    gg=np.array([[198,196,197,202,208,212,217,219],
       [198,196,197,202,208,212,217,219],
       [201,201,202,206,210,213,217,219],
       [215,213,213,214,214,215,218,220],
       [213,213,215,216,216,216,218,221],
       [211,215,217,218,217,216,217,220],
       [218,222,222,221,218,217,218,222],
       [228,229,227,224,220,218,219,224],
       [227,231,230,225,218,216,218,223],
       [228,232,231,222,215,214,217,222],
       [234,234,231,219,212,212,216,220],
       [235,234,229,219,212,212,216,220],
       [235,234,230,219,212,212,216,220]],F)
    g=blur(cv2.remap(gg,np.interp(X,xx,np.arange(len(xx))).astype(F),np.interp(h,yy,np.arange(len(yy))).astype(F),cv2.INTER_LINEAR),5)
    rshift=2.1+6*step(h,360,140)*step(X,1100,830)
    tabletop=np.stack((g-rshift,g,g-1.6+3.3*step(h,95,395)),2)
    clean=compose(back,tabletop,step(h,-2.5,2.5))
    tex=plate[281:385,325:544,1]
    tex=tex-blur(tex,2.2)
    tex=np.tile(tex,(7,6))[:H,:W]
    clean+=tex[...,None]*.76
    table_area=poly((H,W),[(602,241),(725,204),(1012,213),(1094,291),(1130,460),(1132,579),(1041,641),(831,641),(589,631),(559,506),(610,410)],soft=19)
    area=np.maximum(erase,np.maximum(table_area*step(h,-2,3),step(X,673,748)*step(X,1064,978)*step(h,0,8)*step(h,140,82)))
    area=np.maximum(area,step(X,561,584)*step(X,992,976)*step(Y,340,391)*step(Y,634,611))
    return compose(plate,clean,area)
plate=make_plate()

# Small local textures in source frame coordinates, with premultiplied soft edges.
class Part:
    def __init__(self,p,soft=0.85,margin=2.2):
        self.orig=np.floor(np.min(p,axis=0)-6).astype(int)
        x,y=self.orig
        w,h=np.ceil(np.max(p,axis=0)+7-self.orig).astype(int)
        self.x,self.y=np.meshgrid(np.arange(w,dtype=F)+float(x),np.arange(h,dtype=F)+float(y))
        self.alpha=poly((h,w),p,self.orig,soft)
        self.rgb=first[np.clip(self.y.astype(int),0,H-1),np.clip(self.x.astype(int),0,W-1)].astype(F)
        self.margin=margin
    def finish(self):
        a=self.alpha
        # Pull foreground colours out to the contour to avoid a white fringe.
        if self.margin:
            mask=step(cv2.distanceTransform((a>.50).astype('uint8'),cv2.DIST_L2,5),self.margin-1,self.margin+1)
            color=blur(self.rgb*mask[...,None],2.1)/(blur(mask,2.1)[...,None]+1e-6)
            self.rgb=compose(self.rgb,color,(1-mask)*.89)
        self.layer=np.dstack((self.rgb*a[...,None],a))
        return self
    def render(self,dest,M,ref,pt,gain=1.,clip=None,other=None):
        d=pt+M@(self.orig-ref)
        h,w=self.alpha.shape
        coords=np.array([[0,0],[0,h],[w,0],[w,h]])@M.T+d
        l,t=np.maximum(np.floor(coords.min(0)-2).astype(int),0)
        r,b=np.minimum(np.ceil(coords.max(0)+2).astype(int),[W,H])
        if r<=l or b<=t:return
        trans=np.column_stack((M,d-[l,t]))
        mov=cv2.warpAffine(self.layer if other is None else other, trans,(r-l,b-t),flags=cv2.INTER_LINEAR)
        if clip is not None:mov*=clip[t:b,l:r,None]
        region=dest[t:b,l:r]
        region*=1-mov[:,:,3:4]
        region+=mov[:,:,:3]*gain

# Three independently pivoted wrist links. Continue the brushed metal along the
# shaft, using its measured axial direction and cross section at the image edge.
B=V(764,170); C=V(893,220); P=V(838,470); G=V(773,462)
upper=Part([(785-.664*340,-340),(920-.664*340,-340),(920,0),(944,34),(960,49),(979,47),(993,51),(1009,64),(1020,82),(1025,101),(1020,117),(1009,130),(977,150),(959,157),(905,176),(837,210),(798,214),(759,188),(746,156),(764,130),(788,133),(842,103),(839,87),(785,0)],1.55,2.6)
x,y=upper.x,upper.y
stripe=cv2.remap(first,(x-.664*y).astype(F),np.zeros_like(x),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(F)
upper.rgb=compose(upper.rgb,stripe,step(y,0,-1))
# The hidden side of the joint
k=step(y+.22*(x-862),148,162)*step(x,921,902)
u=np.clip((y-128+(x-805)*.39)/80,0,1)
upper.rgb=compose(upper.rgb,np.stack([97-60*u,106-62*u,105-61*u],2),k)
upper.finish()
link=Part([(693,182),(692,168),(697,152),(706,140),(720,126),(737,117),(750,115),(763,117),(781,126),(795,136),(808,143),(835,157),(867,177),(900,193),(920,226),(900,268),(858,286),(823,274),(786,249),(744,222),(731,218),(707,201)],1.16,2.4)
x,y=link.x,link.y
v=step(x,808,853)
grey=82-28*v+8*np.sin((y-160)*.047)
link.rgb=compose(link.rgb,np.stack([grey-10,grey,grey-3],2),step(x+.32*y,883,897))
link.finish()
# Cover the small patch where the two cylinders meet in the original view.
# It becomes visible as the blue wrist turns away.
u=step(upper.x,820,850)*step(upper.y,141,161)*step(upper.x,920,899)
upper.rgb=compose(upper.rgb, np.dstack([upper.rgb[...,1]-10,upper.rgb[...,1],upper.rgb[...,1]-2]),u)
upper.layer[:,:,:3]=upper.rgb*upper.alpha[...,None]
palm=Part([(821,269),(825,246),(828,218),(831,204),(839,190),(851,179),(869,170),(886,165),(906,164),(913,171),(924,171),(940,176),(954,188),(961,201),(961,216),(956,234),(957,247),(952,260),(944,271),(931,318),(923,342),(919,362),(914,385),(906,411),(894,429),(879,436),(857,432),(828,422),(810,410),(802,398),(805,374),(811,335),(817,306)],1.1).finish()
left=Part([(749,401),(757,369),(764,360),(776,348),(781,348),(800,362),(807,379),(815,399),(826,412),(804,417),(799,429),(792,445),(784,449),(777,446),(779,429),(768,421),(767,409),(753,407)],.8,1.65)
left.alpha*=1-poly(left.alpha.shape,[(780,389),(786,381),(793,377),(800,394),(786,397)],left.orig,.8)
left.finish()
right=Part([(869,430),(886,416),(901,406),(907,403),(915,412),(923,415),(930,411),(944,412),(956,417),(959,424),(956,445),(957,459),(941,480),(936,481),(921,477),(915,479),(903,479),(897,495),(891,495),(887,492),(894,467),(886,459),(878,452)],.85,1.8).finish()
# Bouquet, including the stem ends occluded by the gripper housing.
bouquet=Part([(588,506),(606,493),(614,485),(624,482),(630,483),(635,490),(650,485),(673,483),(672,476),(661,473),(638,462),(661,466),(682,469),(658,460),(638,450),(669,453),(718,458),(750,462),(759,461),(780,450),(803,434),(814,424),(824,419),(865,390),(871,385),(879,390),(880,395),(828,434),(822,438),(818,445),(811,449),(783,473),(766,493),(748,515),(739,524),(733,536),(723,564),(728,573),(725,583),(704,602),(689,599),(685,590),(689,582),(681,576),(663,573),(656,577),(651,574),(646,573),(642,561),(640,553),(620,555),(605,553),(609,550),(601,545),(603,541),(600,539),(609,526),(596,523),(589,516),(593,513)],.96,2.05)
x,y=bouquet.x,bouquet.y
s=.81915*(x-G[0])-.57358*(y-G[1])
q=.57358*(x-G[0])+.81915*(y-G[1])
fiber=q+.035*(s-60)+.33*np.sin(.062*s)+.15*np.sin(.2*q+.14*s)
lum=83+11*np.cos(1.23*fiber)+7*np.sin(2*fiber)+4*np.cos(.12*s)-.69*fiber**2
stem=np.stack([lum-13+10*np.sin(fiber),lum,lum*.33-6],2)
# The cut ends are slightly staggered.
stem+=step(s,118,125)[...,None]*np.array([35,28,13],F)
bouquet.alpha*=step(s+1.3*np.sin(q*1.3),127,124)
petals=step(x,747,715)*step(y,480,498)*step(bouquet.alpha,.98,.58)
bouquet.rgb[:,:,1]*=1-.38*petals
bouquet.rgb[:,:,2]*=1-.32*petals
bouquet.rgb=compose(bouquet.rgb,stem,step(s,59,65))
bouquet.finish()
# Stem coordinates and a flexible upper portion for secondary motion.
U=rot(-35)
blossom=step(s,-14,-143)
leaf=step(s,-9,-93)*step(q,-15,-64)
fx,fy=x-float(bouquet.orig[0]),y-float(bouquet.orig[1])
warm=np.stack([1+.102*blossom+.12*leaf,1+.21*blossom+.13*leaf,1+.10*blossom],2)
# Visibility of stem in the throat of the vase, including the lip against the
# front side, and light falloff below its top.
rim=461.3-0.12*(X-446)+28.8*np.sqrt(np.clip(1-((X-446)/35.)**2,0,1))
visibility=step(Y-rim,1.4,-1.4)
shade=1.-.71*step(Y,446,494)
def motion(t):
    approach=step(t,0,17)
    close=step(t,12,23)-step(t,96,106)
    lift=step(t,23,54)
    carry=step(t,36,76)
    turn=step(t,31,75)
    lower=step(t,75,97)
    withdraw=step(t,99,119)
    stretch=step(t,23,42)-step(t,62,86)
    # Track the pinch site through the lift and a curved transfer.
    gp=P+(G-P)*approach+V(-22,-202)*lift+V(-336,26)*carry+V(14,103)*lower
    gp+=V(201,-84)*withdraw+V(8,0)*step(t,98,105)
    gp[1]+=6*math.sin(approach*math.pi)-14*math.sin(carry*math.pi)
    # A tilted wrist pitches the tool over. Its two forearm links follow
    # distinct projected joint angles as the robot changes reach.
    roll=step(t,25,76)
    angle=71*roll-14*withdraw
    scale=1.-.033*approach+.095*lift+.019*stretch-.064*lower+.042*withdraw
    hand=rot(angle)@np.diag([scale,scale*(1-.026*roll)])
    c=gp+hand@(C-P)
    swivel=step(t,27,76)
    wrist=rot(50*swivel-10*withdraw)@np.diag([scale*(1-.073*swivel),scale])
    b=c+wrist@(B-C)
    forearm=rot(5*approach-14*lift+17*carry-9*withdraw)*scale
    # Angle and foreshortening along the length of the stems. After the jaws
    # clear, gravity seats them against the inside of the vase.
    if t<23: f=G.copy()
    elif t<=99: f=gp.copy()
    else: f=V(429,389)
    fall=step(t,99,105)
    settle=max(0,t-105)
    bounce=math.exp(-.24*settle)*math.sin(.72*settle)
    f+=V(9,30)*fall+V(-1.8,-3.8)*bounce
    fa=109*turn+1.6*math.sin(math.pi*turn)+1.2*fall+1.3*bounce
    fs=1+.11*lift-.16*carry-.024*lower
    fw=1+.092*lift-.06*carry-.015*lower
    flower=rot(fa)@U@np.diag([fs,fw])@U.T
    return gp,hand,c,wrist,b,forearm,f,flower,close,roll,lift,carry,lower,withdraw,turn,bounce

# Light sources to the upper left and overhead give the wide penumbra visible
# around the end effector in the reference. Shadows are computed at reduced
# resolution and sampled back onto the same table surface.
D=4
sy,sx=np.mgrid[:H//D,:W//D].astype(F)*D+1.5
table=step(Y-(255.7-.0386*X),-1.5,3)
def projected_shadow(f,M,off,scale,r):
    tr=np.column_stack((M*scale/D,(f+off+M@(bouquet.orig-G)*scale-1.5)/D))
    a=cv2.warpAffine(bouquet.alpha,tr,(W//D,H//D))
    return blur(a,r/D)
def background(gp,hand,c,f,flower,lift,carry,lower,withdraw):
    reach=lift-.46*lower+.36*withdraw
    def pool(pt,a,b,rad,deg=0.):
        dx=sx-pt[0];dy=sy-pt[1]
        u=math.cos(deg);v=math.sin(deg)
        return rad*np.exp(-.5*(((dx*u+dy*v)/a)**2+((dy*u-dx*v)/b)**2))
    shadow=pool(c+V(40,150+94*reach),128,58+20*reach,.15-.058*reach,.28)
    shadow+=pool(c+V(-104,35+104*reach),83,38+19*reach,.117-.062*reach,.34)
    center=gp+V(24,58+145*reach)+hand@V(0,-12)
    shadow+=pool(center,106,41+32*reach,.17-.06*reach,.28)
    shadow+=pool(center+V(-37,5),100,13+38*reach,.15*(1-.88*reach),.27)
    shadow+=pool(gp+V(-82,7+158*reach),101,52+26*reach,.104-.06*reach,.22)
    # Contact and diffuse terms of the flowers. Project toward the back-right
    # on the tabletop as the bunch is turned upright.
    h=lift-.49*lower
    sh=projected_shadow(f,flower,V(10+53*h,16+207*h),1-.33*carry,13+32*h)
    sh2=projected_shadow(f,flower,V(2.8,4.1+143*h),1-.39*carry,4+41*h)
    shadow+=sh*(.21-.104*h)+sh2*(.28*(1-step(lift,.0,.26)))
    shadow=shadow/(1+.42*shadow)
    shadow=cv2.resize(shadow,(W,H),interpolation=cv2.INTER_CUBIC)*table
    return plate*(1-shadow[...,None])

def paint(t):
    gp,hand,c,wrist,b,forearm,f,flower,close,roll,lift,carry,lower,withdraw,turn,bounce=motion(t)
    out=background(gp,hand,c,f,flower,lift,carry,lower,withdraw)
    # Let the broad specular highlight on the brushed shaft track its pitch.
    tex=upper.layer.copy()
    u=upper.x-.664*upper.y
    a=step(upper.y+.47*(upper.x-840),86,74)
    spec=(np.exp(-((u-846+14*carry)**2)/334)-.44*np.exp(-((u-880)**2)/279))*a
    tex[:,:,:3]+=(lift*spec*24*tex[:,:,3])[...,None]
    upper.render(out,forearm,B,b,1+.04*lift,other=tex)
    link.render(out,wrist,B,b,1+.04*lift-.05*roll)
    # Opposing finger travels in the local tool frame.
    back=V(46,23)*close+V(6,-2)*roll
    front=V(-46,-16)*close+V(-4,5)*roll
    # During pickup the back finger passes behind the stems.
    if t>19:left.render(out,hand,P,gp+hand@back)
    sag=8*math.sin(math.pi*turn)+3.6*math.sin(math.pi*2*lift)+3.3*bounce
    shift=blossom*(sag+.034*q*turn)+leaf*turn*7
    mx=fx-.574*shift+.819*(.053*q*blossom*turn)
    my=fy-.819*shift-.574*(.053*q*blossom*turn)
    tex=bouquet.layer.copy()
    tex[:,:,:3]*=1+lift*(warm-1)+.09*lift
    tex=cv2.remap(tex,mx.astype(F),my.astype(F),cv2.INTER_LINEAR)
    if t>=74:
        # Attenuate only the bouquet as it goes inside the opening.
        sh=cv2.warpAffine(shade,np.column_stack((flower,f+flower@(bouquet.orig-G))),bouquet.alpha.shape[::-1],flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        tex[:,:,:3]*=sh[...,None]
    bouquet.render(out,flower,G,f,clip=visibility if t>=74 else None,other=tex)
    if t<=19:left.render(out,hand,P,gp+hand@back)
    # Glints move across the collar as the wrist rotates toward the camera.
    skin=palm.layer.copy()
    z=palm.x+.234*(palm.y-221)-893
    light=step(palm.y,376,353)*step(palm.y,229,279)
    spec=light*(np.exp(-((z-11+53*roll)/19)**2)-.54*np.exp(-((z-40)/29)**2))
    skin[:,:,:3]+=(skin[:,:,3]*roll*(16*spec-4*(z/54)))[...,None]
    palm.render(out,hand,P,gp,1+.067*lift-.035*roll,other=skin)
    right.render(out,hand,P,gp+hand@front,1+.04*lift)
    return out
def frame(t):
    if t==0:return first
    # Integrate over the shutter interval, including jaw rotation and parallax.
    im=paint(t)
    if 2<=t<=21 or 25<=t<=73 or 78<=t<=94 or 98<=t<=117:
        im*=.36
        for offset in (-.104,.104):
            im+=.32*paint(t+offset)
    if t<4:
        im=first+(im-first)*(1-(1-t/4.)**3)
    return np.clip(im+.5,0,255).astype('uint8')
if __name__=='__main__':
    frames=[]
    for t in range(120):
        frames.append(frame(t))
        if (t+1)%24==0: print(f"Rendered {t+1}/120",flush=True)
    print("Writing RGB frames and packed video",flush=True)
    artifact_io.save(frames,root)
