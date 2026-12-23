from pathlib import Path
import numpy as np
import cv2 as cv
from PIL import Image
import artifact_io
from math import cos, sin, pi
cv.setNumThreads(1)
root=Path(__file__).resolve().parent
W,H=1280,720
src=np.asarray(Image.open(root/'first_frame.png').convert('RGB').resize((W,H),Image.Resampling.LANCZOS))
F=np.float32
img=src.astype(F)
Y,X=np.mgrid[:H,:W].astype(F)
rng=np.random.default_rng(2506)
def clip(a):return np.clip(a,0.,1.)
def smooth(x):
    a=clip(x)
    return a*a*(3-2*a)
def blur(im,r):
    if r<.02:return im
    return cv.GaussianBlur(im,(0,0),r)
def poly(points,shape=(H,W),r=0):
    m=np.zeros(shape,np.uint8)
    cv.fillPoly(m,[np.int32(np.array(points)*16)],255,cv.LINE_AA,shift=4)
    return blur(m.astype(F)/255,r)
def mix(a,b,m):
    return a+(b-a)*m[...,None]
def u8(a):return np.uint8(np.clip(a+.5,0,255))
def noise(shape,xs,ys=None):
    h,w=shape
    return cv.resize(rng.normal(size=(int(h/(ys or xs))+1,int(w/xs)+1)).astype(F),(w,h),interpolation=cv.INTER_CUBIC)
def color(g,c):
    return g[...,None]+np.array(c,F)
def paint(t,c,m):
    t[:]=mix(t,np.array(c,F),m)
def expand(m,r):
    return cv.dilate(m, cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,)*2))
def debug(name,im):
    Image.fromarray(u8(im)).save(root/'.tmp'/f'{name}.png')

left=[(-20,-30),(380,-30),(421,24),(446,65),(459,66),(477,90),(475,98),(479,102),(479,120),(487,131),(511,149),(522,168),(530,181),(542,189),(558,195),(563,202),(564,216),(580,211),(590,197),(595,195),(601,196),(610,217),(616,239),(617,290),(628,297),(639,308),(661,337),(667,350),(676,402),(686,458),(692,505),(697,532),(696,539),(690,538),(679,532),(664,520),(650,504),(640,487),(628,460),(623,451),(616,446),(607,433),(598,410),(588,380),(582,373),(559,376),(546,365),(514,364),(510,361),(430,347),(427,344),(426,316),(426,300),(408,299),(366,272),(296,229),(236,182),(223,177),(201,158),(195,144),(193,114),(118,64),(84,49),(38,14)]
hole1=[(571,239),(586.5,236.5),(590.5,249),(593,276),(590,285),(584,276),(572,266)]
hole2=[(544,303),(550,295),(561,306),(571,313),(587,333),(584,334),(569,321),(559,317),(551,307)]
L=poly(left)*(1-poly(hole1))*(1-poly(hole2))
# Silhouette of the stabilizing wrist, its leads, and the two links
right=[(770,405),(778,394),(786,395),(800,401),(813,395),(819,395),(831,402),(854,398),(915,389),(923,389),(950,335),(955,329),(978,327),(990,314),(1013,295),(1058,417),(1134,440),(1148,450),(1140,498),(1163,505),(1164,510),(1189,515),(1197,506),(1205,507),(1216,521),(1211,539),(1227,542),(1288,555),(1290,728),(1258,700),(1215,670),(1192,662),(1100,623),(1084,618),(970,565),(938,554),(914,535),(892,532),(880,526),(870,538),(859,541),(851,527),(846,544),(839,546),(838,527),(847,519),(825,480),(823,458),(805,449),(797,442),(795,430),(782,426),(770,418)]
loop=[(1057,456),(1059,425),(1064,397),(1071,368),(1082,346),(1098,332),(1105,331),(1111,338),(1121,344),(1128,356),(1139,381),(1144,402),(1144,418),(1138,437),(1128,453),(1114,468),(1108,480),(1097,475),(1106,457),(1121,441),(1130,425),(1132,412),(1130,391),(1126,375),(1116,356),(1106,346),(1098,346),(1087,358),(1079,379),(1074,401),(1072,427),(1070,461)]
R=np.maximum(poly(right),poly(loop))
# The bright rim of the bowl is above the bracket in the initial view.
bowlEdge=[(771,120),(1080,120),(1050,273),(1010,299),(985,315),(962,325),(945,326),(920,324),(888,316),(854,300),(790,261)]
bowl=poly(bowlEdge,r=.85)
R*=1-bowl
def plate():
    bg=img.copy()
    grain=noise(X.shape,2)*1.1 + noise(X.shape,15)*1.4 + noise(X.shape,42)*1.7
    # continuation of countertop, backsplash, stove and recessed sink
    v=Y-.014*X
    g=np.interp(v,[-20,75,112,117,119,144,154,158,160,176,178,200,280],
                    [121,104,123,125,86,91,95,113,135,143,59,60,77]).astype(F)
    wall=color(g+grain+clip((X-100)*.003)*12,[0,0,-2])
    paint(wall,color(grain+60,[0,-4,-12]),smooth((v-173)/5))
    paint(wall,color(grain+49,[0,-4,-9]),poly([(274,294),(328,194),(350,192),(339,299)],r=2))
    paint(wall,color(grain+89,[0,-4,-9]),poly([(277,300),(326,196),(330,196),(281,302)],r=1))
    counter=152+clip((X-390)/385)*38+grain+np.minimum(0,(Y-304)*.055)
    surface=color(counter,[0,-2,-5])
    paint(wall,surface,poly([(328,283),(355,218),(394,196),(677,176),(791,215),(790,400),(275,400)],r=2))
    paint(wall,color(grain+101,[-3,-9,-14]),poly([(303,239),(332,280),(390,285),(304,283)],r=1.3))
    # soft shapes in the recess behind the oil
    paint(wall,color(grain+102,[4,-3,-9]),poly([(378,-1),(503,-1),(508,204),(467,211),(440,211),(399,202),(373,189)],r=4))
    paint(wall,color(grain+123,[10,2,-5]),poly([(426,-1),(539,-1),(557,174),(548,197),(523,206),(465,205),(447,194),(447,123),(435,69)],r=4))
    paint(wall,color(grain+125,[14,8,0]),poly([(449,76),(484,94),(508,111),(552,162),(548,179),(527,196),(456,179)],r=2))
    paint(wall,color(grain+98,[5,9,-17]),poly([(475,114),(507,109),(532,111),(535,156),(519,153),(479,149)],r=2))
    paint(wall,color(grain+102,[21,-34,-45]),poly([(482,152),(532,149),(530,175),(482,173)],r=2))
    shadow=poly([(376,191),(474,191),(520,204),(580,187),(621,204),(568,224),(408,215)],r=7)
    wall-=shadow[...,None]*25
    paint(wall,surface-20,poly([(538,191),(591,207),(663,232),(679,262),(543,241)],r=6))
    paint(wall,surface-6,poly([(427,214),(597,219),(682,241),(730,318),(526,342),(356,329)],r=15))
    wipe=np.maximum(expand(L,4),poly([(207,57),(485,175),(554,193),(580,211),(616,238),(629,353),(437,374),(406,302),(329,252)]))
    wipe=np.maximum(wipe,poly([(19,0),(218,0),(237,182),(149,113),(66,104)]))
    paint(bg,wall,blur(wipe,3)*smooth((396-Y)/24))
    patch=poly([(449,207),(541,194),(578,213),(643,244),(674,316),(646,344),(374,329),(309,274),(365,222)],r=15)
    paint(bg,surface-5,patch)
    paint(bg,color(grain+113,[8,0,-5]),poly([(482,148),(497,164),(530,172),(546,163),(543,183),(526,197),(470,191)],r=3)*wipe)
    # steel sink with a bevel and a rounded inside corner
    xd=X-.356*(Y-237)
    yd=Y-.045*(X-1130)
    q=np.hypot(np.maximum(0,1036-xd),np.maximum(0,yd-524))
    d=np.where(yd<524,xd-990,np.where(xd>1036,570-yd,46-q))
    steel=150+grain-clip((Y-398)/201)*3+clip((X-1050)/235)*13
    basin=41+grain+smooth((Y-373)/16)*(35+np.maximum(0,20-abs(Y-452)*.19))
    basin+=smooth((Y-371)/9)*22*np.exp(-((d-16)/18)**2)
    basin+=np.exp(-((Y-382)/4)**2)*20
    basin+=smooth((Y-376)/28)*(12*noise(X.shape,84,33)+grain)
    metal=steel+(basin-steel)*smooth((d-2)/6)
    metal+=np.interp(d,[-90,-50,-41,-38,-33,-23,-5,0,4,6,10],[0,3,-41,30,15,2,16,25,-3,0,0]).astype(F)
    sink=color(metal,[-1,-1,0])
    paint(sink,color(metal,[1,0,-5]),smooth((400-Y)/30)*smooth(d/12))
    # use existing detail around the strainer and on the counter
    rs=expand(R,5)*(1-bowl)
    rs=np.maximum(rs,poly([(802,439),(856,451),(1140,567),(1210,653),(1112,656),(1091,625),(996,614),(870,584),(818,534)],r=4))
    rs=np.maximum(rs,poly([(816,411),(866,396),(924,365),(941,324),(985,305),(1022,299),(1088,312),(1144,324),(1155,425),(1153,484),(1192,518),(1236,524),(1280,515),(1280,719),(1182,711),(941,585),(844,574)],r=8))
    rs*=smooth((Y-291)/14)
    sink+=smooth((424-Y)/74)[...,None]*smooth((971-X)/70)[...,None]*40
    paint(bg,sink,blur(rs,1.6)*(1-bowl))
    # restore worktop at left under arm shadow
    wash=poly([(224,459),(459,462),(462,501),(295,587),(187,609)],r=9)
    paint(bg,color(161+grain,[0,-1,-4]),wash*smooth((X+.36*Y-384)/10))
    # board in slightly converging perspective with re-used wood fibres
    outline=[(447,593),(436,587),(436,581),(488,355),(493,346),(501,343),(803,354),(817,359),(821,369),(847,609),(842,621),(835,622)]
    face=[(453,590),(445,582),(494,354),(501,345),(803,354),(817,359),(821,369),(841,608),(836,615)]
    board=poly(outline,r=1.7)
    top=poly(face,r=1.7)
    yy=Y-0.058*(X-640)
    woodnoise=noise(X.shape,55,6)*2.5+noise(X.shape,20,2)*1.4+grain*.8
    wood=163+clip((X-541)/247)*10+np.interp(yy,[330,370,400,414,455,504,564,621],[6,3,5,0,0,-4,0,3]).astype(F)+woodnoise
    for yc,p in [(389,5),(452,9),(511,9),(547,4),(588,2)]:
        wood-=p*np.exp(-((yy-yc)/1.65)**2)
    wood=color(wood,[0,-35,-59])+clip((460-Y)/100)[...,None]*np.array([0,5,7],F)
    # preserve original flour scatter, narrow seams and surface detail
    residual=img-blur(img,4)
    clean=poly([(493,370),(556,381),(575,386),(582,412),(569,437),(478,438)],r=4)
    clean+=poly([(464,499),(490,497),(511,502),(612,509),(639,513),(645,539),(659,556),(715,557),(740,578),(722,605),(455,585)],r=3)
    clean+=poly([(694,413),(737,412),(742,445),(699,448)],r=2)
    wood+=np.maximum(-5,residual)*clean[...,None]*(.4+.6*smooth((Y-500)/12)*smooth((544-Y)/22))[...,None]
    # board edge and contact shadow
    area=poly([(465,332),(751,340),(813,348),(859,412),(867,645),(413,613)],r=10)
    under=color(157+grain+clip((Y-606)/34)*16,[0,-2,-4])
    under-=blur(np.roll(board,5,axis=0),5)[...,None]*28
    under=mix(under,color(wood[:,:,0]*.71,[0,-19,-31]),board)
    under=mix(under,wood,top)
    area*=np.maximum(board,poly([(790,393),(854,377),(860,578),(851,626),(795,622)],r=6))
    area=np.maximum(area,poly([(462,331),(571,320),(665,316),(692,355),(681,384),(454,384)],r=4)*board)
    area*=1-poly([(693,343),(736,340),(815,348),(834,364),(721,389),(691,388)],r=5)
    paint(bg,under,area)
    paint(bg,color(grain+102,[6,-5,-12]),poly([(446,193),(506,193),(554,186),(564,206),(527,213),(462,206)],r=7))
    paint(bg,color(grain+113,[0,0,0]),poly([(0,0),(69,0),(74,35),(0,30)],r=2))
    paint(bg,color(grain+123,[10,-1,-12]),poly([(541,186),(573,174),(610,198),(630,221),(591,216),(541,211)],r=6))
    paint(bg,color(grain+116,[28,-8,-22]),poly([(490,145),(541,146),(546,173),(539,181),(495,174)],r=2)*.43)
    paint(bg,img,poly([(0,0),(12,0),(43,24),(3,27)],r=.75))
    # scattered flour and long shallow grain
    flakes=poly([(606,581),(661,575),(676,568),(681,602),(623,599)],r=3)
    flakes+=poly([(504,376),(572,377),(576,431),(517,422)],r=3)
    bg+=flakes[...,None]*np.maximum(0,residual-1)*.93
    return bg
bg=plate()
# Coordinates measured in the plane of the cutting board.  Time in video frames.
def S(t,a,b):return float(smooth((t-a)/(b-a)))
def ease(t,keys):
    for (a,x),(b,y) in zip(keys,keys[1:]):
        if t<=b:return x+(y-x)*S(t,a,b)
    return keys[-1][-1]
def motion(t):
    # slight pitch forward, a draw on contact, and lift
    k=ease(t,[(0,687),(10,664),(18,664),(23,665),(30,670),(42,606),(54,605),(60,606),(69,610),(82,549),(96,548),(102,548),(112,556),(121,536),(132,523)])
    v=ease(t,[(0,0),(6,-8),(17,34),(21,41),(24,39),(36,-86),(41,-82),(46,-70),(56,32),(60,39),(63,36),(76,-88),(82,-81),(86,-69),(96,29),(101,37),(103,36),(117,-96),(132,-74)])
    pitch=ease(t,[(0,0),(9,-.023),(17,.025),(23,.047),(35,-.06),(43,-.026),(56,.021),(61,.041),(75,-.057),(83,-.024),(96,.03),(102,.05),(117,-.082)])
    return k,v,pitch
cuts=[664,605,548]
times=[17,56,96]
moves=[(16,-55,-.20,25,39),(18,55,.19,64,78),(19,-48,.107,104,117)]
def shove(t,i):
    dx,dy,rot,a,b=moves[i]
    m=S(t,a,b)
    return dx*m+2.6*sin(m*pi),dy*m,rot*m
contacts=[(705,464),(645,461),(586,457)]
def rightpos(t):
    # tip of the closed fingers follows the top of each cut portion
    for i,(x,y) in enumerate(contacts):
        dx,dy,rot,a,b=moves[i]
        if t<=a:
            if i==0:
                m=S(t,0,11)
                return (782+(x-782)*m-6*sin(pi*m),412+(y-412)*m-9*sin(pi*m),-.093*m,1-m)
            px,py=contacts[i-1]
            ex,ey,theta,_,end=moves[i-1]
            m=S(t,end,a-13)
            h=sin(pi*m)
            return px+ex+(x-px-ex)*m+9*h,py+ey+(y-py-ey)*m-51*h,-.093-.024*(i-1+m)+theta*.52*(1-m)+.058*h,h
        if t<=b:
            vx,vy,r=shove(t,i)
            return x+vx,y+vy,-.093-.024*i+r*.52,0
    m=S(t,117,132)
    return 605+198*m,409-49*sin(pi*m)-7*m,-.085+.105*m,m

def affine(x,y,nx,ny,angle,s=1,stretch=1):
    a=F([[cos(angle),-sin(angle)],[sin(angle),cos(angle)]])*s
    a[:,0]*=stretch
    return np.column_stack((a,F([nx,ny])-a@F([x,y])))
def mapped(A,x,y):
    return A[:,:2]@F([x,y])+A[:,2]
def sprite(im,alpha,edge=.8):
    alpha=blur(alpha,edge)
    return np.dstack([im*alpha[...,None],alpha])
def place(view,spr,A,bounds=None):
    if bounds is None:bounds=(0,0,W,H)
    x,y,w,h=bounds
    T=A.copy()
    T[:,2]-=(x,y)
    layer=cv.warpAffine(spr,T,(w,h),flags=cv.INTER_LINEAR)
    rgb=view[y:y+h,x:x+w]
    rgb[:]=layer[:,:,:3]+rgb*(1-layer[:,:,3:])
def edgeclean(im,m):
    # decontaminate thin edges with the nearest opaque material
    inner=cv.erode(m,np.ones((3,3),np.uint8))
    soft=blur(inner,1.7)
    smear=blur(im*inner[...,None],1.7)/np.maximum(soft[:,:,None],.0001)
    return mix(im,smear,clip(1-inner)*.68*smooth(soft/.10))
def wrist():
    h,w=820,880
    ty,tx=np.mgrid[:h,:w].astype(F)
    u=tx+740
    v=ty+260
    a=u-1280
    # The white link continues outside the source image. Shade its cylindrical surface.
    z=(v-555-.32*a)/(164+.276*a)
    cable=v-668-.87*a+.00092*a*a
    tube=np.interp(z,[0,.035,.26,.53,.72,.89,1],[144,185,189,178,163,133,111]).astype(F)
    tube+=noise(z.shape,3)*1.2
    tube+=6*np.sin(.016*a)
    texture=color(tube,[-4,1,10])
    texture=mix(texture,color(9+noise(z.shape,5)*2,[0,4,9]),smooth((10-abs(cable))/4))
    mask=smooth(100*z)*smooth(100*(1-z))
    bracket=poly([(949-740,340-260),(962-740,319-260),(1005-740,289-260),(1012-740,291-260),(1020-740,312-260),(984-740,341-260)],shape=z.shape)
    metal=color(123+np.minimum(1,(u-956)/32)*22+noise(z.shape,3),[1,1,3])
    texture=mix(texture,metal,bracket)
    mask=np.maximum(mask,bracket*.02)
    sl=np.s_[:460,:540]
    rm=R[260:,740:].copy()
    # reuse photographed joint and sleeve
    weight=np.maximum(1-smooth((u[sl]-1268)/12),1-mask[sl])
    original=edgeclean(img[260:,740:],rm)
    texture[sl]=mix(texture[sl],original,weight*(1-bracket[sl]*(1-clip(rm*2))))
    mask[sl]=np.maximum(rm,mask[sl]*np.maximum(bracket[sl],1-weight))
    return sprite(texture,mask,.83)
rspr=wrist()
# Moving specular reflection across the cylindrical joint
gy,gx=np.mgrid[260:720,740:1280].astype(F)
ga=gy-538-.47*(gx-1140)
chrome=poly([(1129,516),(1218,558),(1192,651),(1101,615)],r=3)[260:,740:]
chrome*=smooth((img[260:,740:,0]-40)/65)
gloss=np.exp(-((ga-9)/18)**2)
def rightarm(view,pose):
    x,y,r,h=pose
    factor=(782-x)/200
    A=affine(42,152,x,y,r,1-.028*(1-h),1+.073*factor)
    delta=10*factor-18*r-3*(1-h)
    shine=chrome*(37*(np.exp(-((ga-9+delta)/18)**2)-gloss)+4*factor)
    moving=rspr.copy()
    moving[:460,:540,:3]+=shine[...,None]
    place(view,moving,A,(535,190,745,530))
# split the forearm from its rotating end effector
def knife():
    global blade_y,blade_x,metalMask,armBase
    clean=edgeclean(img[:559,:711],L[:559,:711])
    # split across the black wrist collar, keep a small overlap
    shade=poly([(278,224),(281,212),(415,293),(429,296),(414,313),(341,278)],shape=clean.shape[:2],r=2)
    paint(clean,np.minimum(35,clean),shade)
    body=L[:559,:711]
    # extend shoulder at top by following the axis
    xx=X[:624,:711].copy()
    yy=Y[:624,:711]-65
    sx=xx-np.minimum(yy,0)*(1.09-1.27*smooth((xx-221)/73)+.91*smooth((xx-345)/48))
    sy=np.maximum(yy,0)
    col=cv.remap(clean,sx,sy,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    mat=cv.remap(body,sx,sy,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    armBase=sprite(col,mat,.8)
    blade_y,blade_x=np.mgrid[154:559,375:711].astype(F)
    metalMask=poly([(618,293),(645,315),(672,344),(705,539),(681,550),(630,502),(622,450),(634,442),(630,397),(624,370),(633,365)],shape=(559,711),r=2)[154:,375:]*armBase[219:,:,3][:,375:]
knife()
def leftarm(view,pose):
    k,v,theta=pose
    raiseZ=-v/90
    scale=1+.047*raiseZ
    A=affine(687,480,k+v*(.15-theta)+3*raiseZ,480+v,theta,scale,1+(.0011*(687-k)))
    px,py=mapped(A,457,280)
    B=affine(457,280+65,px,py,theta*.45-.11*raiseZ+.00023*(687-k),1+.025*raiseZ,1-.00063*(687-k))
    # Smooth change of orientation through the wrist, with the blade rigid.
    patch=armBase.copy()
    l=blade_y-(blade_x-650)*.38
    ref=18*(np.exp(-((l-492)/35)**2)-np.exp(-((l-492-v*.75+theta*190)/35)**2))
    ref+=raiseZ*(9+24*np.exp(-((blade_x-648-.14*(blade_y-386)-21*raiseZ)/13)**2))
    ref+=theta*125
    patch[219:,375:,:3]+=metalMask[...,None]*ref[...,None]
    A[:,2]-=65*A[:,1]
    Ai,Bi=cv.invertAffineTransform(A),cv.invertAffineTransform(B)
    x,y=X[:603,:725],Y[:603,:725]
    u=Ai[0,0]*x+Ai[0,1]*y+Ai[0,2]
    v=Ai[1,0]*x+Ai[1,1]*y+Ai[1,2]
    m=smooth((635-u-.53*(v-65))/165)
    u+=m*(Bi[0,0]*x+Bi[0,1]*y+Bi[0,2]-u)
    v+=m*(Bi[1,0]*x+Bi[1,1]*y+Bi[1,2]-v)
    layer=cv.remap(patch,u,v,cv.INTER_LINEAR)
    view[:603,:725]=layer[:,:,:3]+view[:603,:725]*(1-layer[:,:,3:])

# Local material coordinates for the dough. Smooth section between the two rims,
# with a plane delimiting each fresh cut.
patch=np.s_[352:599,445:847]
U,V=X[patch],Y[patch]
tex=noise(U.shape,2.3)*1.25+noise(U.shape,6)*1.35+noise(U.shape,11)*1.1
rind=poly([(738,459),(755,458),(771,459),(780,461),(794,472),(796,480),(793,485),(783,492),(766,494),(756,499),(744,501)],r=.95)[patch]
rind_rgb=img[patch].copy()
rind_rgb+=smooth((V+.57*(U-750)-481)/16)[...,None]*F([22,25,26])
rind_rgb+=8
def food(t,view):
    # lateral displacement, compression, and spring-back
    parts=[]
    sep=[S(t,a-6,a+.1) for a in times]
    loading=[S(t,a-9,a-3)*(1-S(t,a+6,a+13)) for a in times]
    force=[S(t,a-7,a-1)*(1-S(t,a+3,a+9)) for a in times]
    for i in range(4):
        lo=cuts[i] if i<3 else 465
        hi=cuts[i-1] if i else 726
        if i<3:
            dx,dy,ang=shove(t,i)
            f=loading[i]
            p=force[i]
            gap=sep[i]
            n=(hi+lo)*.5
            cy=480+(n-664)*.058
            x=U-n-dx
            y=V-cy-dy
            u=n+(x*cos(ang)+y*sin(ang))/(1+.0005*dy+.018*f)
            v=cy+(y*cos(ang)-x*sin(ang)-1.5*f)/(1+.0006*dy-.064*f)
        else:
            u,v=U,V
            f=p=gap=0
        g=force[i-1] if i else 0
        # Slightly oblique sections, tapered as the knife passes
        a=u-lo-(v-(480+(lo-664)*.058))*(.12+.014*i)
        b=hi-u+(v-(480+(hi-664)*.058))*(.12+.014*(i-1))
        if not i:b=726-u+(v-481)*.155
        lower=np.interp(u,[484,492,495,503,516,534,559,591,623,652,678,702,733],
                        [468,470,477,482,487,488,490,494,497,498,500,503,508]).astype(F)
        upper=np.interp(u,[484,492,495,502,518,540,579,608,634,670,694,725],
                        [464,463,456,452,450,451,453,455,458,459,459,459]).astype(F)
        pinch=p*clip(1-a/17)**2+g*clip(1-b/14)**2
        upper+=pinch*7
        lower+=pinch*2
        edgeL=gap*smooth((20-a)/16)
        edgeR=(sep[i-1] if i else 1)*smooth((20-b)/16)
        lower-=1.55*edgeL+.6*edgeR
        upper+=edgeL*2.2+edgeR*1.25
        undulate=gap*np.sin((u-lo)*.135+i*2.1)
        lower+=.9*undulate
        upper+=1.05*undulate
        z=clip((v-upper)/(lower-upper))
        rounding=abs(z-.46)**5*94
        d=np.minimum(np.minimum(v-upper,lower-v),u-492.5)
        endA=gap*(3.4+rounding+1.9*(1-z)+1.35*p)+(gap-1)*3
        endB=(sep[i-1] if i else 1)*(2.4+rounding*.55+g)+(sep[i-1]-1 if i else 0)*3
        if i==0:endB=rounding*.4
        dist=np.minimum(d,np.minimum(a-endA,b-endB))
        fibers=cv.remap(tex,(u-445).astype(F),(v-352).astype(F),cv.INTER_LINEAR)
        mask=smooth((dist+1.35+fibers*.13)/2.7)
        # broad overhead bounce, slightly cooler shadow on the exposed face
        lum=194+10*clip((u-492)/215)+fibers*1.22+11*np.sin(z*3.65)-9*smooth((z-.69)/.31)
        lum-=5*np.exp(-((d-1)/3.6)**2)
        lum-=gap*(25+9*z)*smooth((endA+10.5-7*z-a)/4.1)
        lum+=gap*6*np.exp(-((a-14)/6)**2)
        lum-=edgeR*3+edgeL*2
        lum-=pinch*17
        lum-=6*smooth((5-b)/4)*(sep[i-1] if i else 1)
        lum-=f*4
        c=color(lum,[0,-4,-7])
        parts.append((c,mask))
    parts.append((rind_rgb,rind))
    full=np.maximum.reduce([m for c,m in parts])
    spread=np.roll(full,(6,-6),(0,1))
    cast=blur(spread,4.7)
    close=blur(np.roll(full,(3,-2),(0,1)),1.65)
    base=view[patch]
    base-=cast[...,None]*F([29,32,29])+close[...,None]*F([26,26,24])
    for c,m in parts:
        paint(base,c,m)
    base[:]=blur(base,.77)
    return full
# Soft light above and to the right of the cutting board. The cast shadow
# moves away from the knife and softens with elevation.
def shade(points,sigma):
    return poly((np.array(points,F)+[240,-160])*.5,shape=(360,800),r=sigma*.5)
leftShade=shade([(116,474),(362,486),(495,454),(549,439),(598,441),(638,466),(650,522),(651,571),(618,582),(592,584),(563,581),(535,573),(496,551),(473,526),(458,497),(379,517),(296,548),(189,606),(79,619)],4.1)
leftShade*=.38+.62*smooth((np.arange(800,dtype=F)*2-360)/348)
leftShade+=.24*shade([(464,462),(519,379),(609,412),(658,440),(641,544),(544,510)],22)
leftShade=np.minimum(leftShade,1)
palm=shade([(751,410),(781,408),(800,436),(847,440),(859,516),(888,553),(863,573),(816,550),(783,550),(770,579),(809,606),(750,591),(762,553),(767,523),(748,499),(767,470),(785,459)],5.2)
palm+=.55*shade([(763,419),(875,470),(975,526),(1124,631),(1157,646),(1243,713),(1030,726),(812,555)],13)
palm=np.minimum(palm,1)
def shadow(view,t,l,r,mat):
    k,v,theta=l
    x,y,ang,h=r
    lev=clip((38-v)/129)
    # move the two silhouettes on the table
    a=affine(440,180,k-19-90*lev,519+(k-687)*.073-4*lev,theta*.29,2+lev*.26)
    b=affine(506,130,x-11-h*4,y+7+h*4,ang,2+.14*h)
    window=np.s_[260:720,0:1280]
    a[1,2]-=260
    b[1,2]-=260
    ls=cv.warpAffine(leftShade,a,(W,460))
    rs=cv.warpAffine(palm,b,(W,460))
    ls=blur(ls,lev*5.1+.25)
    ls*=1-.16*lev
    rs*=.84
    # secondary broad shadow cast by the links
    front=np.s_[92:339,445:847]
    ls[front]=mix(ls[front][...,None],np.roll(ls[front],(-3,7),(0,1))[...,None],mat)[:,:,0]
    tipX=U-x
    tipY=V-y
    tip=np.exp(-((tipX-5)/26)**2-((tipY-8)/16)**2)*(1-h)
    rs[front]=np.maximum(rs[front],tip*1.66)
    # knife contact and darkening of the pressed edge
    distance=U-k-(V-480)*(.15-theta)
    reflection=np.exp(-((distance+4+lev*32)/(6+lev*9))**2)
    # Narrow projected blade, converging with the knife at contact
    bladeShadow=smooth((distance+54+80*lev)/12)*smooth((-distance-104*lev+2)/(5+20*lev))*smooth((V-427)/64)*smooth((577+v*.11-22*lev-V)/15)
    ls[front]=np.maximum(ls[front],bladeShadow*.89)
    ls[front]+=reflection*smooth((V-387)/28)*smooth((540+v-V)/13)*(.58-.53*lev)
    amount=ls+.97*rs-.4*ls*rs
    view[window]*=1-amount[...,None]*F([.31,.335,.349])

def scene(t):
    im=bg.copy()
    l=motion(t)
    r=rightpos(t)
    mat=food(t,im)
    shadow(im,t,l,r,mat)
    leftarm(im,l)
    rightarm(im,r)
    return im

def timecode(i):
    return i*132/119

def render():
    # Match lighting to the initial exposure while the arms begin to move.
    # Only carry over residuals on the stationary parts of the scene.
    reference=scene(0)
    stable=1-blur(expand(np.maximum(L,R),3),1)
    delta=(img-reference)*stable[:,:,None]
    frames=[src]
    for i in range(1,120):
        t=timecode(i)-.46*(1-S(i,1,6))
        # Short shutter interval. Sample the rapid movements of the links
        # and the motion of the soft dough at the same times.
        rgb=scene(t)
        if i<119:
            rgb*=.42
            for dt in (-.165,.165):
                rgb+=scene(t+dt)*.29
        if i<10:
            rgb+=delta*(1-S(i,0,10))
        if i==1:
            rgb=rgb*.72+img*.28
        frames.append(u8(rgb))
        if (i+1)%20==0:print('Rendered',i+1,flush=True)
    return frames

if __name__=='__main__':
    frames=render()
    artifact_io.save(frames,root)
    print('Saved RGB frames and player.',flush=True)
