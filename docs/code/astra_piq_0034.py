"""Reconstruct the tabletop experiment, using the supplied photograph as the texture source."""
from pathlib import Path
import math,sys
try:
    import cv2
except ImportError:
    sys.path.append('[workspace path]')
    import cv2
import numpy as np
from PIL import Image
import artifact_io
cv2.setNumThreads(1)
root=Path(__file__).resolve().parent
photo=np.array(Image.open(root/'first_frame.png').convert('RGB'))
pi=math.pi
# Scene units are the narrow dimension of a block. X along the line,
# Y towards the viewer, Z above the tabletop.
A,B,C,F,D,H,DX,DY=.400244,.29509,-.01371926,1740.935,31.293917,1.62486,.443094,3.38471
bases=np.array([[-6.89,-.046,-.0273,0],[-4.46,-.063,-.014,0],[-2.24,.115,-.0157,0],[0,.041,.055,0],[2.011,-.051,.0216,0],[3.892,.005,.0462,.12343]])
def project(xyz):
    u,v,z=np.moveaxis(np.asarray(xyz),-1,0)
    x=DX+u*np.cos(B)+v*np.sin(B)
    depth=u*np.sin(B)-v*np.cos(B)
    y=DY-depth*np.sin(A)-z*np.cos(A)
    d=D+depth*np.cos(A)-z*np.sin(A)
    return np.stack([640+F*(np.cos(C)*x-y*np.sin(C))/d,360+F*(np.sin(C)*x+y*np.cos(C))/d],-1)
center=np.array([9.347,-9.572,2.796])
speed=.47
def arm(t):
    c,s=math.cos(speed*t),math.sin(speed*t)
    return (np.array([[9.16,-9.57,2.933],[4.63,-.24,2.933]])-center)@np.array([[c,s,0],[-s,c,0],[0,0,1]])+center

def simulation():
    # Planar rigid bodies. Contact constraints at table corners, neighbouring
    # blocks, and the end of the motor driven dowel. Coulomb friction limits
    # each tangential impulse.
    dt=1/960
    inertia=26/12
    mass_inv=np.tile([1.,1.,1/inertia],7)
    a=bases[:,3]
    q=np.stack([bases[:,0]+.5*np.cos(a)-2.5*np.sin(a),.5*np.sin(a)+2.5*np.cos(a),a],1)
    states=[q.copy()]
    vel=np.zeros(21)
    vel[15:18]=[-3.72,.26,1.46]
    for step in range(1152):
        t=step*dt
        xy=q[:,:2]
        c,s=np.cos(q[:,2]),np.sin(q[:,2])
        right=np.stack([c,s],1)
        up=np.stack([-s,c],1)
        foot=xy-.5*right-2.5*up
        lefttop=foot+5*up
        constraints=[]
        def contact(i,j,point,n,gap,mu,extra=0.,bounce=0.):
            if gap>.023:return
            axis=np.array([n,[-n[1],n[0]]])
            J=np.zeros((2,21))
            for body,sign in [(i,1),(j,-1)]:
                if body>=0:
                    J[:,body*3:body*3+2]=sign*axis
                    r=point-xy[body]
                    J[:,body*3+2]=sign*(axis[:,1]*r[0]-axis[:,0]*r[1])
            W=J*mass_inv
            eff=1/(J*W).sum(axis=1)
            bias=extra-gap/dt*(.23 if gap<0 else 1)
            if bounce and gap<.006 and J[0]@vel<-2:
                bias=max(bias,-bounce*(J[0]@vel))
            constraints.append([J,W,eff,bias,mu,0.,0.])
        for i in range(6):
            for p in (foot[i],foot[i]+right[i],lefttop[i]):
                contact(i,-1,p,[0.,1.],p[1],.54,bounce=.14)
            if i:
                n=right[i-1]
                contact(i,i-1,lefttop[i],n,(lefttop[i]-xy[i-1])@n-.5,.24,bounce=.045)
        end=arm(t)[1]
        if end[1]>-.91:
            n=-right[5]
            p=end[[0,2]]
            gap=(xy[5]-p)@n-.5-.135
            contact(5,-1,p,n,gap,.08,(center[1]-end[1])*speed*n[0])
        vel[1:18:3]-=655*dt
        for it in range(18):
            for con in constraints:
                J,W,e,bias,mu,p,r=con
                new=max(0.,p+e[0]*(bias-J[0]@vel))
                if new or p:
                    vel+=W[0]*(new-p)
                    lim=mu*new
                    tang=min(lim,max(-lim,r-e[1]*(J[1]@vel)))
                    vel+=W[1]*(tang-r)
                    con[5:]=new,tang
        q+=dt*vel[:18].reshape(6,3)
        states.append(q.copy())
    return np.array(states)
# Measured corners: the first four points on the upper end, two on the
# lower front edge and the visible back foot.
ref=np.array([
[[245,317],[306,311],[251,355],[316,348],[277,589],[285,634],[346,625]],
[[395,301],[451,295],[411,335],[470,329],[414,562],[432,610],[486,601]],
[[531,289],[585,283],[556,325],[612,319],[536,545],[558,593],[612,584]],
[[651,270],[703,263],[686,302],[740,295],[652,533],[685,570],[735,562]],
[[757,258],[808,251],[794,288],[848,282],[757,511],[788,549],[839,541]],
[[825,254],[875,239],[868,283],[919,269],[849,499],[885,534],[936,520]]],np.float32)
def clip(x):
    return np.clip(x,0,1)
def byte(x):
    return np.clip(x+.5,0,255).astype('uint8')
def blur(a,s):
    return cv2.GaussianBlur(a,(0,0),s)
def mix(a,b,w):
    return a+(b-a)*w[...,None]
def polygon(mask,points,val=1):
    cv2.fillConvexPoly(mask,np.rint(points*16).astype(np.int32),val,shift=4)
def reconstruct():
    rng=np.random.default_rng(1234)
    src=photo.astype(np.float32)
    y,x=np.indices(photo.shape[:2],dtype=np.float32)
    mask=x*0
    for r in ref:polygon(mask,r[[0,1,3,6,5,4]])
    dist=cv2.distanceTransform((1-mask).astype('uint8'),cv2.DIST_L2,5)
    # Height-dependent detail in the grain. Continue texture through hidden
    # areas by resampling unobscured strips with perspective-corrected slant.
    grain=src-blur(src,13)
    detail=0
    normalization=0
    for i,(mid,origin,span) in enumerate([(250,109,105),(396,132,89),(531,111,107),(685,132,87),(824,107,95),(964,119,100)]):
        slope=.42+(mid-530)*.00104
        local=x-mid-slope*(y-480)
        u=origin+local+(.42+(origin-530)*.00104)*(y-480)
        v=y+(i*41%83)-21
        u=225-abs((u%450)-225)
        w=clip((span-abs(local))/28)
        tm=cv2.remap(grain,u,v,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
        detail=detail+w[...,None]*tm
        normalization=normalization+w*w
    detail/=np.sqrt(np.maximum(.16,normalization))[...,None]
    # A second supply of grain for the better focused, near part of the table.
    g2=0
    n=0
    for i,mid in enumerate(range(190,1130,180)):
        u=1107+x-mid+(.00102*(1107-mid))*(y-530)
        v=y+37+(i*37%57)
        w=clip((128-abs(u-1107))/48)
        g2+=w[...,None]*cv2.remap(grain,u,v,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)
        n=n+w*w
    detail=mix(detail,g2/np.sqrt(np.maximum(n,.18))[...,None],clip((y-390)/105))
    # Diffuse colour field under the original row and the platform.
    field=np.array([
     [[140,106,71],[144,110,75],[142,108,73],[127,97,72],[118,91,68],[113,84,57],[109,80,55],[106,77,52]],
     [[145,110,74],[149,114,76],[149,112,74],[137,103,72],[121,90,64],[103,73,46],[93,66,36],[89,62,33]],
     [[148,112,75],[153,117,78],[150,112,74],[144,106,70],[133,97,61],[120,86,51],[92,63,33],[88,61,31]],
     [[150,111,72],[157,118,77],[154,114,73],[149,109,71],[141,103,67],[131,96,60],[116,84,52],[105,75,46]],
     [[153,112,71],[160,118,76],[158,114,72],[155,111,70],[147,106,68],[138,100,64],[132,96,61],[124,90,59]],
     [[155,114,71],[159,116,73],[158,113,70],[155,110,69],[146,105,66],[139,101,65],[135,98,63],[134,97,62]],
     [[156,115,70],[157,114,69],[156,111,68],[152,106,66],[145,101,63],[137,98,61],[136,98,62],[134,98,62]],
     [[156,114,69],[155,111,65],[154,109,66],[150,106,65],[141,99,60],[136,96,60],[135,96,60],[133,97,62]]
    ],np.float32)
    wood=cv2.remap(field,(x-215)/105,(y-300)/50,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)+detail
    # Feather within real photographic detail, away from the original shadows.
    changed=clip((14-dist)/10)
    region=clip((y-436+(x-320)*.094)/57)*clip((675-y-(x-320)*.154)/43)*clip((x-202)/105)*clip((999-x)/57)
    changed=np.maximum(changed,region)*clip((y-266+.10*(x-250))/20)
    wood+=rng.normal(0,.85,x.shape).astype('f')[...,None]
    clean=wood.copy()
    # The recessed seam of the turntable follows the ellipse of the lid.
    bottom=307+.056*(x-915)+81.7*np.sqrt(clip(1-((x-915)/213)**2))
    top=202+.028*(x-921)+67*np.sqrt(clip(1-((x-921)/219)**2))
    edge=top+23
    plate=clip((x-700)/5)
    wall=np.stack([13+6*clip((853-x)/140),8+3*clip((842-x)/110),7+clip((842-x)/110)],-1)
    wall+=clip((edge-y)/3)[...,None]*[1,1,2]
    wall-=np.exp(-((y-edge)/3.6)**2)[...,None]*[8,6,5]
    wall+=clip((top-y+1.6)/3.4)[...,None]*[54,56,58]
    wall-=clip((y-bottom+12)/14)[...,None]*[6,4,3]
    wall+=rng.normal(0,.7,x.shape)[...,None]
    alpha=plate*clip((bottom-y+2)/4)
    clean-=np.exp(-np.maximum(y-bottom,0)/9)[...,None]*[31,25,16]*plate[...,None]
    clean=mix(src,mix(clean,wall,alpha),changed)
    # Remove the old spindle tape and dowel near the centre of the lid.
    holder=clip((np.maximum(abs(x-895)/98,abs(y-226)/45)-1)*-6)*clip((top-y-.1)/3)
    lid=src.copy()
    lid[:]=[67,65,68]
    lid+=rng.normal(0,.65,x.shape)[...,None]
    clean=mix(clean,lid,holder)
    return byte(clean)
# Camera rays, expressed in the same coordinates as the mechanics.
ca,sa,cb,sb,cc,sc=np.cos(A),np.sin(A),np.cos(B),np.sin(B),np.cos(C),np.sin(C)
rot=np.array([[cc,-sc,0],[sc,cc,0],[0,0,1]])@np.array([[cb,sb,0],[-sa*sb,sa*cb,-ca],[ca*sb,-ca*cb,-sa]])
eye=-rot.T@np.array([DX*cc-DY*sc,DX*sc+DY*cc,D])
def box(i,q):
    x,z,a=q
    bx,by,yaw,_=bases[i]
    # Allow small yaw as corner contacts line the pieces up.
    yaw*=1-.53*math.sin(a)
    c,s,cy,sy=math.cos(a),math.sin(a),math.cos(yaw),math.sin(yaw)
    off=.5*c-2.5*s
    cen=np.array([x+off*(cy-1),by-sy*off,z])
    return cen,np.array([[c*cy,-c*sy,s],[sy,cy,0],[-s*cy,s*sy,c]])
extent=np.array([.5,H/2,2.5])
corners=(np.indices((2,2,2)).reshape(3,-1).T*2-1)*extent
paint=np.float32([[199,162,0],[173,44,5],[200,111,103],[17,64,18],[13,91,139],[74,38,81]])
caps=np.float32([[198,168,1],[178,67,48],[205,128,128],[48,89,55],[38,111,161],[86,58,104]])
left=np.float32([[199,162,5],[166,56,20],[192,102,93],[35,40,18],[22,41,57],[23,11,27]])
lit=np.float32([[213,177,7],[202,64,26],[234,137,128],[28,88,37],[19,113,162],[100,56,108]])
def prepare_maps():
    maps=[]
    for i,r in enumerate(ref):
        dst=np.float32([[0,320],[64,320],[64,0],[0,0]])
        m=cv2.warpPerspective(photo,cv2.getPerspectiveTransform(r[[2,3,6,5]],dst),(65,321),flags=cv2.INTER_CUBIC).astype('f')
        m-=paint[i]
        m[:6]=m[6];m[315:]=m[314]
        m[:,:7]=m[:,7:8];m[:,59:]=m[:,58:59]
        maps.append(np.clip(m,-45,32))
    return maps
maps=prepare_maps()
def render_piece(buf,dep,i,q,boxes,jitter):
    cen,axes=boxes[i]
    pr=project(corners@axes+cen)
    x0,y0=np.maximum(np.floor(pr.min(0)-3).astype(int),0)
    x1,y1=np.minimum(np.ceil(pr.max(0)+4).astype(int),[1280,720])
    # Limit the ray calculation to the convex projection of this piece.
    mask=np.zeros((y1-y0,x1-x0),np.uint8)
    polygon(mask,cv2.convexHull((pr-[x0,y0]).astype('f')))
    iy,ix=np.where(mask)
    iy+=y0;ix+=x0
    rd=(np.float32(np.stack([(ix-640+jitter[0])/F,(iy-360+jitter[1])/F,np.ones_like(ix)],1))@np.float32(rot@axes.T))
    ro=np.float32((eye-cen)@axes.T)
    rad=.069
    bounds=extent.astype('f')-rad
    lamb=(np.where(rd>0,-1,1).astype('f')*(bounds+rad)-ro)/rd
    d=lamb.max(1)
    # Round over the twelve edges with a constant-radius fillet.
    for _ in range(4):
        hit=ro+rd*d[:,None]
        diff=hit-np.clip(hit,-bounds,bounds)
        length=np.sqrt((diff**2).sum(1))
        cos=-np.sum(diff*rd,axis=1)/np.maximum(length,.001)
        d+=np.minimum(.18,np.maximum(0,length-rad)/np.maximum(.05,cos))
    good=(length<=rad+.003)&(cos>0)&(d<dep[iy,ix])
    d=d[good]; iy=iy[good]; ix=ix[good]
    hit=hit[good]; normal=diff[good]/length[good,None]
    nx,ny,nz=normal.T
    u,v,w=hit.T
    ang=q[2]
    tex=maps[i][np.clip(np.rint((w+2.5)*64).astype(int),0,320),np.clip(np.rint((u+.5)*64).astype(int),0,64)]
    # Smoothly change diffuse and reflected light with face direction.
    l=clip(ang/1.45)
    end=(1-l)*caps[i]+l*(left[i]*.70+paint[i]*.15)
    side=(1-l)*lit[i]+l*(caps[i]*.73+lit[i]*.27)
    sideleft=(1-l)*left[i]+l*paint[i]*.26
    front=paint[i]+tex
    col=front*ny[:,None]**2+np.where(nx[:,None]<0,sideleft,side)*nx[:,None]**2+np.where(nz[:,None]>0,end,paint[i]*.65)*nz[:,None]**2
    world=hit@np.float32(axes)+np.float32(cen)
    norm=normal@np.float32(axes)
    # Broad softbox reflections on the varnished edges.
    shine=clip(norm@np.float32([-.454,.788,.416]))**34
    shine2=clip(norm@np.float32([.53,.527,.664]))**24
    col+=(shine*40+shine2*33)[:,None]
    # Pigment variation on the newly exposed, longer side.
    side_tex=maps[i][np.clip(np.rint((w+2.5)*64).astype(int),0,320),np.clip(np.rint((v/H+.5)*59+3).astype(int),0,64)]
    col+=side_tex*nx[:,None]**2
    col+=((.034*np.cos(1.55*w+.5)+.038)*(nx**2))[:,None]*col
    col+=((.031*w/2.5)*l)[:,None]*col
    sparkle=clip(norm@np.float32([.092,.844,.528]))**65
    col+=sparkle[:,None]*21
    col+=((1-clip(abs(u)/.5))*.4)[:,None]
    shade=1-.23*np.exp(-np.maximum(world[:,2],0)*8)
    for j in [i+1,i-1]:
        if j<0 or j>=6:continue
        o,R=boxes[j]
        other=(world-o.astype('f'))@R.T.astype('f')
        delta=other-np.clip(other,-extent.astype('f'),extent.astype('f'))
        r=np.sqrt(np.sum(delta**2,axis=1))
        facing=clip(-np.sum((norm@R.T.astype('f'))*delta,axis=1)/(r+.0001))
        shade*=1-(.52*facing+.115)*np.exp(-r*2.1)
        if j==i+1:
            # Cast shadow of the next block across the upper face.
            light=np.float32([.56,-.06,1])@R.T
            a=(-extent-other)/light
            b=(extent-other)/light
            near=np.maximum(0,np.minimum(a,b).max(1))
            far=np.maximum(a,b).min(1)
            shade*=1-.32*clip(.5+(far-near)/(.36+near*.58))*clip(nx+.055)
    col*=shade[:,None]
    buf[iy,ix,:3]=col;buf[iy,ix,3]=1
    dep[iy,ix]=d
def pieces(q,boxes,jitter=(0,0)):
    buf=np.zeros((720,1280,4),np.float32)
    depth=np.full((720,1280),1e6,'f')
    for i in range(6):render_piece(buf,depth,i,q[i],boxes,jitter)
    # Depth of field grows towards the back of the row.
    buf[180:]=blur(buf[180:],.54)
    buf[180:,:520]=blur(buf[180:,:520],.31)
    buf[180:,745:]=blur(buf[180:,745:],.6)
    return buf
def hull(im,pts,val=1.):
    polygon(im,cv2.convexHull(np.float32(pts)),val)
def shade_table(bg,boxes):
    light=np.ones((360,640,3),np.float32)
    for dx,dy,strength,sigma in [(-.42,-.41,[.158,.15,.115],4.4),(.40,-.78,[.25,.26,.177],9.5),(-.05,-.07,[.137,.146,.155],5.5)]:
        tot=0
        for k in range(3):
            shad=np.zeros((360,640),np.float32)
            for o,axes in boxes:
                p=corners@axes+o
                if p[:,2].min()>[.4,1.6,6][k]:continue
                t=clip(([.4,1.6,6][k]-p[:,2].min())/max(.01,p[:,2].max()-p[:,2].min()))
                if t<1:
                    # Clip each vertical / sloping edge at the shadow slice.
                    pts=[p[p[:,2]<=[.4,1.6,6][k]]]
                    for ax in (1,4):
                        edges=p[np.arange(8)^ax]
                        a=(p[:,2]-[.4,1.6,6][k])
                        b=edges[:,2]-[.4,1.6,6][k]
                        inter=(a<0)&(b>0)
                        if inter.any():
                            pts.append(p[inter]+(edges-p)[inter]*(a[inter]/(a-b)[inter])[:,None])
                    p=np.concatenate(pts)
                p+=p[:,2:]*[dx,dy,-1]
                hull(shad,project(p)*.5)
            tot=np.maximum(tot,blur(shad,sigma*[.18,.45,1][k]))
        light*=1-tot[...,None]*np.float32(strength)
    # Colour bleeding and contact occlusion.
    for i,(o,axes) in enumerate(boxes):
        patch=np.zeros(light.shape[:2],'f')
        p=corners@axes+o
        pts=p[p[:,2]<1.4].copy()
        pts[:,2]=0
        hull(patch,project(pts)*.5)
        reflection=blur(patch,16)
        hue=paint[i]-paint[i].mean()
        light+=reflection[...,None]*hue*.0020
        light*=1-.29*blur(patch,1.6)[...,None]
        # Very close to the foot, the block cuts out most of the sky.
        contact=np.zeros(light.shape[:2],'f')
        p=(corners@axes+o)
        a=p[[0,2]].copy()
        a[:,2]=0
        ends=project(a)*.5
        cv2.line(contact,tuple(np.rint(ends[0]).astype(int)),tuple(np.rint(ends[1]).astype(int)),1.,3)
        light*=1-.33*blur(contact,1.15)[...,None]
        light*=1-.32*blur(contact,3.55)[...,None]
    return bg*cv2.resize(light,(1280,720),interpolation=cv2.INTER_LINEAR)
def spinning_arm(img,t):
    # A painted black tape fastening and a pale cylindrical wood dowel.
    p,end=arm(t)
    along=end-p
    axis=along/np.linalg.norm(along)
    cross=np.array([axis[1],-axis[0],0.])
    def polar(u,v,z):
        return p+u*along+v*cross+np.array([0,0,z])
    u0=project([p,end])
    x0,y0=np.maximum(np.int32(u0.min(0)-[149,109]),[0,0])
    x1,y1=np.minimum(np.int32(u0.max(0)+[145,182]),[1280,720])
    img=img.copy()
    crop=img[y0:y1,x0:x1]
    local=np.array([x0,y0])
    def proj(coords):
        return project(coords)-local
    Y,X=np.indices(crop.shape[:2],dtype=np.float32)
    X+=x0;Y+=y0
    lid=clip((1-((X-921)/219)**2-((Y-202-.028*(X-921))/67)**2)*22)
    sh=lid*0
    for offset in ([-.24,-.14,-.14],[.06,-.12,-.14]):
        shade=lid*0
        hull(shade,proj([polar(u,v,0)+offset for v in (-.14,.14) for u in (.05,.55)]))
        sh+=blur(shade,2.5)*.32
    for u in [.13,.35]:
        pts=[polar(u+k,v,-.135) for k,v in [(-.057,-.52),(.062,-.52),(.067,.38),(-.064,.34)]]
        a=lid*0
        hull(a,proj(pts))
        sh+=blur(a,3)*.46
    crop*=1-clip(sh*.98)[...,None]*lid[...,None]
    # Shadow beyond the rim falls onto the tabletop.
    for dx,dy,k in [(-1.23,-1.19,.09),(1.17,-2.25,.115)]:
        a=lid*0
        hull(a,proj([polar(u,v,-2.933)+[dx,dy,0] for u in (.47,1.) for v in (-.14,.14)]))
        valid=clip((crop[:,:,0]-76)/36)*clip((crop[:,:,0]-crop[:,:,2]-14)/20)
        crop*=1-(valid*blur(a,8)*k)[...,None]
    # Small strips wrap over the dowel where it meets the rotating disk.
    lay=np.zeros((*lid.shape,4),np.float32)
    for u,wd,hw,base in [(.075,1.29,.054,48),(.348,1.34,.063,55)]:
        pt=[polar(u+k,v,-.131) for k,v in [(-hw,-wd-.09),(hw,-wd+.09),(hw+.005,wd-.04),(-hw+.01,wd)]]
        polygon(lay,proj(pt),(base,base-2,base,1))
        polygon(lay,proj([pt[1],pt[2],pt[2]+along*.009,pt[1]+along*.009]),(37,34,38,1))
    c0=proj(polar(.072,0,0))
    c1=proj(end)
    area=lid*0
    cv2.line(area,tuple(np.int32(c0)),tuple(np.int32(c1)),1.,26)
    iy,ix=np.where(area)
    r=np.stack([(X[iy,ix]-640)/F,(Y[iy,ix]-360)/F,np.ones_like(ix)],1)@rot
    rp=r@cross;rz=r[:,2]; ax=r@axis
    o=eye-p
    op=o@cross;oz=o[2];ox=o@axis
    # Intersect camera rays with the side and the cut end of the wood.
    a=rp*rp+rz*rz
    b=op*rp+oz*rz
    radius=.137
    disc=a*radius**2-(oz*rp-op*rz)**2
    length=np.linalg.norm(along)
    d=(-b-np.sqrt(np.maximum(0,disc)))/a
    stop=(length-ox)/ax
    far=(-b+np.sqrt(np.maximum(0,disc)))/a
    d=np.where(ax<0,np.maximum(d,stop),d)
    s=(ox+d*ax)/length
    ok=(d<=far)&(disc>=0)&(s>=.071)&(s<=1.00001)
    h=(oz+rz*d)/radius
    w=(op+rp*d)/radius
    phi=np.arctan2(w,h)
    grain=1.8*np.sin(29*phi+.7*np.sin(s*13))+1.1*np.cos(15*phi+7*s)+1.3*np.sin(13*s)
    lit=clip(.90*h+.38*w*(cross[0]*.2+cross[1]*.98))
    rgb=np.array([142,101,69])+lit[:,None]*[71,80,82]+grain[:,None]
    rgb+=np.cos(s[:,None]*12+phi[:,None]*4)*[1.2,1.9,2]
    rgb[s>.99999]=[168,128,86]
    lay[iy[ok],ix[ok],:3]=rgb[ok]
    lay[iy[ok],ix[ok],3]=1
    # Folded gaffer tape, including the centre join.
    knots=[(-.51,-.129,47),(-.381,-.118,27),(-.282,.055,33),(-.147,.161,48),(.017,.183,55),(.157,.17,49),(.29,.084,36),(.376,-.118,23),(.49,-.133,42)]
    for j in np.argsort([np.linalg.norm(eye-polar(.2,(a[0]+b[0])*.5,.06)) for a,b in zip(knots,knots[1:])])[::-1]:
        e,f=knots[j:j+2]
        for t1,t2,shade in [(.067,.172,3),(.172,.192,-4),(.192,.349,0)]:
            pts=[polar(t,k[0]-.092,k[1]) for t,k in [(t1,e),(t1,f),(t2,f),(t2,e)]]
            val=e[2]+shade
            polygon(lay,proj(pts),(val,val-4,val-1,1))
    # Defocus increases gently towards the far side of the turntable.
    layer=blur(lay,1.63+.42*np.sin(speed*t*.73)**2)
    if t<1.65:
        focus=clip((Y-247)/99)*clip((1.65-t)/.5)
        layer=mix(layer,blur(lay,.87),focus)
    crop[:]=crop*(1-layer[:,:,3:])+layer[:,:,:3]
    return img

def generate():
    clean=reconstruct()
    states=simulation()
    yield photo
    rng=np.random.default_rng(2654)
    noise=rng.normal(0,.86,photo.shape[:2]).astype('f')
    # Retain the source pixels of stationary objects up to the propagating
    # contact. The moving pieces and newly exposed surfaces use the renderer.
    Y,X=np.indices(photo.shape[:2],dtype=np.float32)
    def scene(q):
        return [box(i,q[i]) for i in range(6)]
    for frame in range(1,120):
        t=frame/24
        if frame<=14:
            q=states[40*frame]
            bg=shade_table(clean,scene(q))
            samples=[0,6,6,6,6,6,6,7,8,9,10,14,23,10,8][frame]
            fg=np.zeros((720,1280,4),np.float32)
            for k in range(samples):
                shutter=((k+.5)/samples-.5)*.345
                sample=40*(frame+shutter)
                j=int(sample)
                pose=states[j]+(sample-j)*(states[j+1]-states[j])
                jitter=((k*.754877666+.25)%1-.5,(k*.569840291+.21)%1-.5)
                fg+=pieces(pose,scene(pose),jitter)
            fg/=samples
            fg[:,:,:3]+=noise[...,None]*fg[:,:,3:4]
        arm_bg=spinning_arm(bg,t)
        out=arm_bg*(1-fg[:,:,3:])+fg[:,:,:3]
        if frame<12:
            boundary=[0,739,737,643,642,621,520,504,386,362,160,80][frame]
            capture=clip((boundary-X)/36)
            soft=clip((boundary+15-X)/145)
            capture=capture*clip((649-Y)/36)+soft*clip((Y-613)/36)
            capture*=clip((X+170-frame*42)/48)+clip((560-Y)/66)
            capture=clip(capture)

            out=mix(out,photo,capture)
        yield byte(out)
        if frame%12==0:print('Rendered',frame,flush=True)

# Back the frame sequence with a sequential file during packing. The
# per-pixel archive has a different memory layout from the image sequence.
class RGBFrames:
    def __init__(self,path):
        self.path=path
    def __len__(self):
        return 120
    def __getitem__(self,i):
        if not 0<=i<120:raise IndexError(i)
        size=720*1280*3
        return np.fromfile(self.path, np.uint8, count=size, offset=i*size).reshape(720,1280,3)

if __name__=='__main__':
    import os, hashlib, gc
    key=hashlib.sha256(Path(__file__).read_bytes()+photo.tobytes()).hexdigest()[:16]
    scratch=root/'.tmp'
    scratch.mkdir(exist_ok=True)
    rgb=scratch/(key+'.rgb')
    if not rgb.exists() or rgb.stat().st_size!=120*720*1280*3:
        with rgb.open('wb') as f:
            for frame in generate():
                frame.tofile(f)
        del frame
    gc.collect()
    print('Packing RGB frames',flush=True)
    artifact_io.save(RGBFrames(rgb),root)
    rgb.unlink()
