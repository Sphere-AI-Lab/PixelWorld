"""Regenerate the fivefold cue-ball mass edit from the supplied RGB frames."""
from pathlib import Path
import cv2
import numpy as np
import artifact_io

ROOT = Path(__file__).resolve().parent
# The centers all lie on the longitudinal center line of the bed. Distance
# units are the change in image x per unit bed length at the opening 8-ball.
# Perspective is determined by the rails and the ball tracks. Times are in frames.
VP = 789.87
X0 = 639.5
HIT = 13.5
GAP = 15.797
WALL = 285.38
SLOW = np.array([.063105, .057005])
# Speed fits on either side of the first collision, and after the far rail.
INCOMING, CUE_OUT, EIGHT_OUT, RETURN = 10.72215, .88810, 9.95375, 6.45075
RAIL_TIME = 45.01536
REST = (EIGHT_OUT-CUE_OUT)/INCOMING
CUSHION = RETURN/(EIGHT_OUT-SLOW[1]*(RAIL_TIME-HIT))
ORIGINAL_RATIO = EIGHT_OUT/(INCOMING-CUE_OUT)


def motion(multiplier):
    """Continuous rolling with Coulomb resistance and instantaneous normal impulses."""
    mass = multiplier*ORIGINAL_RATIO
    p = np.array([-GAP, 0.])
    v = np.array([INCOMING, 0.])
    t = HIT
    result = np.zeros((96, 2))
    dt = np.arange(14)-t
    result[:14, 0] = p[0]+INCOMING*dt-SLOW[0]*dt**2/2

    def advance(h):
        moving = np.minimum(abs(v)/SLOW,h)
        a = -np.sign(v)*SLOW
        return p+moving*(v+moving*a/2), v+moving*a

    def collide():
        impulse = (1.+REST)*(v[0]-v[1])/(1.+1./mass)
        v[0] -= impulse/mass
        v[1] += impulse

    collide()
    for frame in range(14,96):
        while t < frame:
            q, _ = advance(frame-t)
            wall = q[1] > WALL
            contact = q[1]-q[0] < GAP
            if not (wall or contact):
                p,v = advance(frame-t)
                t = frame
                break
            # Find the actual impact between frames, including a possible
            # stop from cloth friction during this step.
            lo,hi = 0.,frame-t
            for _ in range(40):
                h = (lo+hi)/2
                q,_ = advance(h)
                if (q[1]>WALL if wall else q[1]-q[0]<GAP):
                    hi=h
                else:
                    lo=h
            p,v=advance(hi)
            t+=hi
            if wall:
                p[1]=WALL
                v[1]*=-CUSHION
            else:
                p[1]=p[0]+GAP
                collide()
        result[frame]=p
    return result


def project(s, cue=False):
    scale = VP/(VP+s)
    dx = s*scale
    y = 349.70-.5830*dx if cue else 350.36-.5811*dx
    return X0+dx,y,(15.64 if cue else 14.89)*scale


def ramp(z):
    z=np.clip(z,0,1)
    return z*z*(3-2*z)


# Work in a small region around the path. Keep the actual source pixels
# elsewhere, including the slight frame-to-frame compression variations.
LEFT,TOP,RIGHT,BOTTOM = 546,174,920,434
Y,X = np.mgrid[TOP:BOTTOM,LEFT:RIGHT]


def clean_bed(crops):
    # At the beginning the only occluder here is the 8-ball. Fit the local
    # felt gradient from an annulus around the ball and its shadow.
    plate = crops[0].astype(float)
    u,v = (X-637.)/40, (Y-357.)/40
    r = np.hypot(u,v)
    basis = np.stack([np.ones_like(u),u,v,u*v,u*u,v*v],-1)
    keep = (r>1.03)&(r<1.54)
    coeff = np.linalg.lstsq(basis[keep],plate[keep],rcond=None)[0]
    plate += ramp((1.12-r)*4)[...,None]*(basis@coeff-plate)
    return plate


def map_patch(img,u,v):
    return cv2.remap(img,(u-LEFT).astype('f'),(v-TOP).astype('f'),
                     cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)


def eight_sample(s, measured):
    # The number's observed roll period along this line is 50.5. Choose
    # a view by both angle and location so that markings reverse at each hit.
    idx = np.arange(17,96)
    d = measured[idx,1]-s
    phase = (d+25.25)%50.5-25.25
    # In the final stretch the nearby rail is reflected in the surface.
    if s>265:
        return idx[np.argmin(abs(d))]
    angle = (s+20)%50.5-20
    cost = phase**2 + (d*(.020 if -8<angle<14 else .073))**2
    cost += 1e3*(measured[idx,1]>266)
    return idx[np.argmin(cost)]


def composite(bed, plate, crops, factual, state, cue):
    s = state[0 if cue else 1]
    x,y,r = project(s,cue)
    idx = 34 if cue else eight_sample(s,factual)
    ox,oy,source_radius = project(factual[idx,int(not cue)],cue)
    # Sample in the tangent plane of the sphere. The reference is always
    # from this same shot, including the specular reflections and penumbra.
    i,j = int(round(x))-LEFT,int(round(y))-TOP
    sl = np.s_[j-54:j+64,i-62:i+62]
    dx,dy = X[sl]-x,Y[sl]-y
    rho = np.hypot(dx,dy)
    u = ox+dx*(source_radius/r)
    v = oy+dy*(source_radius/r)
    if cue:
        # Contract the rear of the shadow slightly as elevation decreases.
        v += np.maximum(dy-r,0)*.12*(x-ox)/150
    sample = map_patch(crops[idx].astype('f'),u,v)
    base = map_patch(plate,u,v)
    dest = bed[sl]
    # Separate the opaque ball, the contact shadow and the original felt.
    # Use the image residual for soft shadows and the sphere silhouette for
    # occlusion against the other ball or the cushion.
    alpha = ramp((r+1.64-rho)/3.28)
    reach = np.hypot(dx/r+.14,dy/r-.67)
    shadow = ramp((3.18-reach)/1.15)
    if not cue:
        # Exclude the resting cue ball present in some late source patches.
        shadow *= ramp((np.hypot(u-629.9,v-355.3)-19)/12.)
        shadow *= ramp((2.15-rho/r)/.8) + (1-ramp((2.15-rho/r)/.8))*ramp((dy/r+.2)*3)
    residual = (sample-base)*np.maximum(shadow,alpha)[...,None]
    if cue:
        # The nearer white sphere occludes the ball behind it. Decontaminate
        # the soft edge using the local background on both sides of the cut.
        other_x,other_y,other_r = project(state[1])
        overlap = ramp((other_r+2-np.hypot(X[sl]-other_x,Y[sl]-other_y))/3.5)
        lum = sample[...,0]*.72+sample[...,1]*.28
        bgl = base[...,0]*.72+base[...,1]*.28
        matte = np.clip((lum-bgl)/np.maximum(98.-34.*dy/r,38.),0,1)
        matte = np.maximum(matte,ramp((r+.5-rho)/2.35))
        alpha += overlap*(matte-alpha)
    dest += residual + alpha[...,None]*(base-dest)


def generate():
    src = np.load(ROOT/'source_pixels.npz')['rgb']
    crops = src[:,TOP:BOTTOM,LEFT:RIGHT].copy()
    plate = clean_bed(crops)
    factual = motion(1.)
    changed = motion(5.)
    assert np.min(changed[:,1]-changed[:,0]) >= GAP-1e-6
    assert np.max(changed[:,1]) <= WALL
    for t in range(14,len(src)):
        bed = crops[t].astype(float)
        # Restore just the source footprints. Include the shadow cast
        # toward the camera and the occlusion on the green cushion.
        for k in range(2):
            x,y,r = project(factual[t,k],k==0)
            reach = np.hypot(X-x+.18*r,Y-y-.55*r)/r
            bed += ramp((4.75-reach)/1.3)[...,None]*(plate-bed)
        for cue in [False,True]:
            composite(bed,plate,crops,factual,changed[t],cue)
        src[t,TOP:BOTTOM,LEFT:RIGHT] = np.clip(np.rint(bed),0,255).astype('uint8')
    return src


if __name__ == '__main__':
    artifact_io.save(generate(),ROOT)
