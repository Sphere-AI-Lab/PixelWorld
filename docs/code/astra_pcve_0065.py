"""Reconstruct the two-tile impact and reproject the source surfaces."""
from pathlib import Path
from math import sin, cos, radians
import subprocess
import numpy as np
import cv2
import artifact_io

ROOT = Path(__file__).resolve().parent
cv2.setNumThreads(1)

# One length unit is a tile height. Time is measured in 24-fps frames.
# Fit from the front edges, bottom corners and the pre-impact fall.
THICK = .151
WIDTH = .5085
G = .0123
ANGLE = .608
OMEGA = .061
PITCH = sin(ANGLE) + THICK
CONTACT_FRAME = 20  # zero-based, 0.1 frame after first touch


def launch(a, base, speed):
    """Centre of mass and velocity given the bottom right pivot."""
    dx = (sin(a)-THICK*cos(a))/2
    dy = (cos(a)+THICK*sin(a))/2
    return [base+dx, dy, a], [dy*speed, -dx*speed, speed]


def corners(body):
    x, y, a = body
    u, v = cos(a), sin(a)
    return np.array([[x+f*u+l*v, y-f*v+l*u] for f,l in
                     [(THICK/2,-.5),(-THICK/2,-.5),(THICK/2,.5),(-THICK/2,.5)]])


def dynamics(mass, count):
    """Planar rigid bodies with gravity, ordinary contact and Coulomb friction."""
    p1,v1 = launch(ANGLE, 0, OMEGA)
    p2,v2 = launch(0, PITCH, 0)
    q = np.array(p1+p2)
    v = np.array(v1+v2)
    # The changed mass also multiplies the moment of inertia.
    inv_mass = np.array([1., 1., 12/(1+THICK**2)]*2)
    inv_mass[3:] /= mass
    # Chosen by matching angles during the first few frames after impact.
    floor_friction, tile_friction, restitution = .44, .36, .14
    steps = 10
    dt = 1/steps
    poses = []
    for step in range(steps*count):
        v[1::3] -= G*dt
        c,d = corners(q[:3]), corners(q[3:])
        contacts = []
        # The two rows of each Jacobian measure normal and tangential
        # relative speed at the contact. Both feet can lift and slide.
        for z,i in [(c,0),(d,3)]:
            for x,y in z[:2]:
                if y < .02:
                    j = np.zeros((2,6))
                    j[:,i:i+3] = [[0,1,q[i]-x],[1,0,y-q[i+1]]]
                    contacts.append((j,y,floor_friction))
        n = np.array([-cos(q[5]),sin(q[5])])
        tangent = np.array([sin(q[5]),cos(q[5])])
        r = c[2]-q[:2]
        s = c[2]-q[3:5]
        j = np.array([np.r_[b,r[1]*b[0]-r[0]*b[1],-b,s[0]*b[1]-s[1]*b[0]]
                      for b in [n,tangent]])
        contacts.append((j, n@(c[2]-d[1]), tile_friction))
        J = np.vstack([j for j,_,_ in contacts])
        target = np.zeros(len(J))
        target[::2] = [-max(b,.25*b)/dt for _,b,_ in contacts]
        if step == 0:
            target[-2] = -restitution*(J[-2]@v)
        dv = inv_mass*J
        scale = 1/np.sum(dv*J,axis=1)
        impulse = np.zeros(len(J))
        # Project the impulses onto their admissible ranges until the
        # contacts agree on a velocity for each tile.
        for _ in range(48):
            change = 0.
            for k,(_,_,friction) in enumerate(contacts):
                i = 2*k
                old = impulse[i]
                val = max(0.,old+(target[i]-J[i]@v)*scale[i])
                v += (val-old)*dv[i]
                impulse[i] = val
                change += abs(val-old)
                if val>0 or impulse[i+1]!=0:
                    i += 1
                    old = impulse[i]
                    u = friction*val
                    val = np.clip(old-(J[i]@v)*scale[i],-u,u)
                    v += (val-old)*dv[i]
                    impulse[i] = val
                    change += abs(val-old)
            if change < 1e-10:
                break
        q += v*dt
        if step % steps == 0:
            poses.append((q[2],q[5],corners(q[:3])[0,0],corners(q[3:])[0,0]-PITCH))
            if len(poses)>10 and abs(q[5])<1e-5 and np.max(abs(v))<1e-5:
                poses.extend([poses[-1]]*(count-len(poses)))
                break
    return np.array(poses)


# Pinhole camera from the four sets of source corners.
def project(tile, tilt, slide):
    yaw, pitch, roll = map(radians,(-3.233875,15.382522,-.739109))
    a,b = cos(yaw),sin(yaw)
    c,d = cos(pitch),sin(pitch)
    e,f = cos(roll),sin(roll)
    R = (np.array([[a,0,b],[0,1,0],[-b,0,a]]) @
         np.array([[1,0,0],[0,c,-d],[0,d,c]]) @
         np.array([[e,-f,0],[f,e,0],[0,0,1]]))
    p = np.array([[-THICK,0,0],[0,0,0],[-THICK,1,0],[0,1,0],
                  [-THICK,1,-WIDTH],[0,1,-WIDTH],[-THICK,0,-WIDTH],[0,0,-WIDTH]])
    u,w = cos(tilt),sin(tilt)
    p = p @ np.array([[u,-w,0],[w,u,0],[0,0,1]])
    p[:,0] += (-.11009945,.61202838)[tile]+slide
    xyz = p@R.T + [-.85366854,-.46818537,-4.48449267]
    return (xyz[:,:2]*[-1409.57,1409.57]/xyz[:,2:] + [639.5,359.5]).astype(np.float32)


def smooth(x):
    t = np.clip(x,0.,1.)
    return t*t*(3-2*t)


def blend(a,b,t):
    return a+(b-a)*t[...,None]


class Surfaces:
    """Transfer colour from nearby measured views via the projected tile planes."""
    def __init__(self, src):
        self.contact = src[CONTACT_FRAME]
        self.upright = src[CONTACT_FRAME-1]
        self.y,self.x = np.mgrid[154:566,248:636].astype(np.float32)
        self.grid = np.stack((self.x,self.y),axis=-1)
        # Measured orientations of the contact-frame templates.
        self.first = project(0,.6105,0)
        self.second = project(1,.0026,0)
        self.vertical = project(1,0,0)

    def plane(self,p,ref,indices):
        H = cv2.getPerspectiveTransform(p[indices],ref[indices])
        return cv2.perspectiveTransform(self.grid,H)

    def transfer(self,p,ref,right):
        x,y = self.x,self.y
        front = self.plane(p,ref,[0,1,3,2])
        top = self.plane(p,ref,[2,3,5,4])
        # Transition between planes at their common projected edge.
        line = p[2,1]+(x-p[2,0])*(p[3,1]-p[2,1])/(p[3,0]-p[2,0])
        wt = smooth((line-y+2)/4)
        if right:
            side = self.plane(p,ref,[1,7,5,3])
            edge = p[3,0]+(y-p[3,1])*(p[1,0]-p[3,0])/(p[1,1]-p[3,1])
            diagonal = p[3,1]+(x-p[3,0])*(p[5,1]-p[3,1])/(p[5,0]-p[3,0])
            ws = smooth((x-edge+2)/4)*smooth((y-diagonal+2)/4)
            return blend(blend(front,top,wt),side,ws)
        return blend(front,top,wt)

    def render(self,pose):
        a,b,s,t = pose
        p = project(0,a,s)
        q = project(1,b,t)
        x,y = self.x,self.y
        first = self.transfer(p,self.first,False)
        second = self.transfer(q,self.second,True)
        base = self.transfer(q,self.vertical,True)
        # Follow each silhouette a few pixels outward into the smooth
        # tabletop. The contact edge of tile 2 occludes tile 1.
        left = q[2,0]+(y-q[2,1])*(q[0,0]-q[2,0])/(q[0,1]-q[2,1])
        width = np.clip((y-250)*.43,6,68)
        transition = smooth((x-left+width+1)/width)
        field = blend(first,second,transition)
        # Keep the original lighting around the join, and recover fine
        # pip and bevel details from the fully vertical pre-contact view.
        upright_weight = smooth((x-left-3)/12)*smooth((615-x)/25)
        field = blend(field,base,upright_weight)
        falloff = (smooth((y-154)/13)*smooth((566-y)/56)*
                   smooth((x-251)/36)*smooth((630-x)/39))
        field = blend(self.grid,field,falloff)
        def sample(image):
            return cv2.remap(image,field,None,cv2.INTER_LANCZOS4,
                             borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        patch = blend(sample(self.contact),sample(self.upright),upright_weight)
        frame = self.contact.copy()
        frame[154:566,248:636] = np.clip(np.rint(patch),0,255).astype(np.uint8)
        return frame


def generate():
    src = np.load(ROOT/'source_pixels.npz')['rgb']
    # The mass change has no visible effect while the second tile is at rest.
    poses = dynamics(10.,len(src)-CONTACT_FRAME)
    print('Second tile peak tilt (degrees):',np.degrees(poses[:,1].max()),flush=True)
    assert poses[:,1].max()<.02 and abs(poses[-1,1])<1e-4
    scene = Surfaces(src)
    frames = list(src[:CONTACT_FRAME])
    last = None
    for pose in poses:
        if last is None or not np.array_equal(pose,last):
            frame = scene.render(pose)
        frames.append(frame)
        last = pose
    return frames


if __name__ == '__main__':
    frames = generate()
    artifact_io.save(frames,ROOT)
    subprocess.run(['ffmpeg','-loglevel','error','-y','-framerate','24',
                    '-i',str(ROOT/'frames/%02d.png'),'-frames:v','96','-an',
                    '-c:v','libx264','-threads','4','-crf','12','-preset','medium',
                    '-pix_fmt','yuv420p','-movflags','+faststart',str(ROOT/'dominoes.mp4')],
                   check=True)
