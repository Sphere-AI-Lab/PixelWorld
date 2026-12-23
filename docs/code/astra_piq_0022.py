"""Render the continuation of a rolling ball using the supplied photograph."""
from pathlib import Path
import sys
import json
import importlib.util

# The minimal Python environment may keep the local numpy and Pillow installs
# in the wheel cache instead of the interpreter's site-packages.
for package in ("numpy", "PIL"):
    if importlib.util.find_spec(package) is None:
        cache = Path.home()/".cache/uv/archive-v0"
        ext = sys.implementation.cache_tag
        for folder in cache.glob(f"*/{package}"):
            if next(folder.glob(f"**/*.{ext}*.so"), None):
                sys.path.insert(0, str(folder.parent))
                break

import numpy as np
from PIL import Image
import artifact_io

ROOT = Path(__file__).resolve().parent
SPEC = json.loads((ROOT/'task_spec.json').read_text())
FRAME = np.array(Image.open(ROOT/'first_frame.png'))
H, W, _ = FRAME.shape
FPS = SPEC['fps']


def smooth(x):
    t = np.clip(x, 0., 1.)
    return t*t*(3-2*t)


def unit(v):
    return v/np.linalg.norm(v)


def clean_table():
    """Extend the plank pattern through the ball and its two cast shadows."""
    clean = FRAME.copy()
    y, x = np.mgrid[355:462, 637:926]
    # Put neighboring strips into a shared coordinate system along the grain.
    vx, vy = 3850., 127.
    yp = vy+(y-vy)*(vx-800)/(vx-x)

    def grain(u, v):
        j = vy+(v-vy)*(vx-u)/(vx-800)
        row = np.floor(j).astype(int)
        a = (j-row)[..., None]
        return (1-a)*FRAME[row, u]+a*FRAME[row+1, u]

    def profile(lo, hi):
        u = np.arange(lo, hi)[None, :]
        rows = np.arange(345, 470)
        colors = grain(u, rows[:, None]).mean(axis=1)
        return np.stack([np.interp(yp, rows, ch) for ch in colors.T], axis=-1)

    left, right = profile(616, 666), profile(908, 947)
    blend = np.clip((x-641)/286., 0, 1)[..., None]
    base = (1-blend)*left+blend*right
    # Slight curvature of illumination across the board.
    base += (4*blend*(1-blend))*[1.35, 1.45, 1.8]
    source = x-273
    detail = grain(source, yp)
    mean = sum(grain(source+i, yp+j) for i in (-15,-7,0,7,15)
               for j in (-1.7, 0, 1.7))/15
    fill = base+1.08*(detail-mean)

    def oval(cx, cy, a, b, slope, feather):
        d = np.hypot((x-cx)/a, (y-cy-slope*(x-cx))/b)
        return smooth((1.-d)/feather)
    weight = np.maximum.reduce([
        oval(804,400,64,44,-.08,.158),
        oval(748,417,97,25,.255,.32),
        oval(840,415,75,30,-.354,.31),
        oval(805,432,82,22,-.044,.38)])
    alpha = weight[..., None]
    clean[y,x] = np.rint(np.clip(fill*alpha+FRAME[y,x]*(1-alpha),0,255))
    return clean


PLATE = clean_table()

# Pinhole projection in metres. x points right, y down, z away from the camera.
F = 1100.
PRINCIPAL = np.array([640.,360.])
R = .033
VX, VY = 3780.,134.
D = unit(np.array([VX-640,VY-360,F]))
UP = unit(np.array([.008,-1.,(VY-360-.008*(VX-640))/F]))
C0 = np.array([163.65,39.68,F])*R/35.12
CONTACT = C0-R*UP
LEVEL = CONTACT@UP
# The plane through the optical centre and the right-hand edge of the table.
EDGE = np.array([-.420, 1., (360-301+.420*(989-640))/F])
DIST = -(CONTACT@EDGE)/(D@EDGE)
ROLL_AXIS = np.cross(UP,D)
V0, DECEL = 1.04, .21
LEAVE = (V0-np.sqrt(V0**2-2*DECEL*DIST))/DECEL
SHUTTER = .51/FPS


def project(c):
    return PRINCIPAL+F*c[:2]/c[2]


def trajectory(t):
    # Constant rolling resistance up to the edge and free flight thereafter.
    airborne = max(0., t-LEAVE)
    distance = V0*t-.5*DECEL*(t*t-airborne**2)
    center = C0+D*distance-UP*(4.905*airborne**2)
    return center, distance/R


def rays(x,y):
    return np.stack([(x-640)/F,(y-360)/F,np.ones_like(x)],axis=-1)


def on_table(ray):
    return ray*(LEVEL/(ray@UP))[...,None]


def light_dir(dx,dy):
    # Invert the projected shadow of the centre to find a light direction.
    q = on_table(rays(*(project(CONTACT)+[dx,dy])))
    return unit(C0-q)


LIGHTS = [(light_dir(-54,-14.8), np.array([.142,.199,.248]), .075),
          (light_dir( 35,-18.7), np.array([.151,.141,.132]), .088)]


def shade_table(point, center):
    # Penumbrae widen with distance from the occluder. Compute distances
    # from the ball centre to the two rays from each receiver.
    q = (center-point)/R
    d2 = np.sum(q*q,axis=-1)
    result = np.ones_like(q)
    for l, color, spread in LIGHTS:
        t = q@l
        rho = np.sqrt(np.maximum(0.,d2-t*t))
        coverage = smooth(.5+(1-rho)/(.115+spread*np.maximum(t,0)*3.2))
        result -= (coverage*smooth(t/0.3))[...,None]*color
    radius2 = np.maximum(0., d2-1)
    ao = .465*np.exp(-radius2/.076)+.141*np.exp(-radius2/.94)
    return result*(1-ao[..., None])


def intersect(ray, table, board, c):
    # Cross product gives distance to each viewing line. A small soft
    # margin models the nap of the felt and the camera's spatial sampling.
    k = (ray@c)/np.sum(ray*ray,axis=-1)
    offset = (ray*k[...,None]-c)/R
    d2 = np.sum(offset**2,axis=-1)
    opacity = smooth(.5+(1-d2)*6.5)
    depth = R*np.sqrt(np.maximum(0.,(1-d2)/np.sum(ray*ray,axis=-1)))
    front = k-depth
    if c@UP <= LEVEL+R:
        opacity *= 1-board*smooth(.5+(front-table[...,2])/.0025)
    active = opacity>0
    normal = offset[active]-ray[active]*(depth[active,None]/R)
    return opacity, active, normal


def coord_frame(x,y):
    a = unit(np.asarray(x))
    b = unit(y-a*(a@y))
    return np.stack([a,b,np.cross(a,b)],axis=1)


# Orient a tennis-ball seam to the sliver visible at lower left in frame 0.
seam_ray = rays(788,426)
seam_dir = unit(seam_ray)
seam_offset = (seam_dir*(C0@seam_dir)-C0)/R
seam_n = seam_offset-seam_dir*np.sqrt(1-seam_offset@seam_offset)
tangent = np.array([.48,-1.,0.])
tangent -= seam_ray*(seam_n@tangent)/(seam_n@seam_ray)
INIT = coord_frame(seam_n,tangent)@coord_frame([1.,1.,0.],np.array([-.707,.707,-2.30])).T


def rotation(axis,theta):
    x,y,z = axis
    skew = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(theta)*skew+(1-np.cos(theta))*(skew@skew)


def felt(n,theta):
    px,py,pz = (n@(rotation(ROLL_AXIS,theta)@INIT)).T
    # A smooth closed seam on the sphere. Divide by the surface gradient
    # to keep the groove's physical width nearly constant.
    gap = pz-1.15*(px*px-py*py)
    grad = np.sqrt(np.maximum(.5,1+2.30**2*(px*px+py*py)-(2*gap-pz)**2))
    d = gap/grad
    seam = 18*np.exp(-(d/.037)**2)-3*np.exp(-(d/.075)**2)
    nap = np.sin(px*103+py*107)*np.sin(pz*126-px*29)+np.sin(pz*52-py*58)*np.cos(px*34+py*32)
    return (seam+2.7*nap)[:,None]*[1.,.97,.87]


def illumination(n):
    # Broad diffuse lobes. Coefficients will be estimated in the same
    # exposure and colour space as the original photograph.
    x,y,z = n.T
    cols = [np.ones_like(x),x,y,z,x*y,x*z,y*z,x*x,y*y]
    for a,b in [(-.7,0),(-.3,-.1),(.32,-.34),(.61,-.26),(.43,.25),
                (.06,.75),(-.42,.56),(-.15,-.74),(.1,.1)]:
        cols.append(np.exp(-((x-a)**2+(y-b)**2)/.136))
    return np.stack(cols,axis=1)


def blur(img, sigma):
    """Small separable lens filter, also used for the lighting basis."""
    out = img
    radius = int(np.ceil(sigma*2.7))
    weights = np.exp(-.5*(np.arange(-radius,radius+1)/sigma)**2)
    weights /= weights.sum()
    for axis in (0,1):
        out = sum(w*np.roll(out,i-radius,axis=axis) for i,w in enumerate(weights))
    return out


def exposure(index, coeff=None):
    solve = coeff is None
    time = index/FPS
    u,v = np.rint(project(trajectory(time)[0])).astype(int)
    region = np.s_[v-73:v+81, u-178:min(W,u+127)]
    y,x = np.mgrid[region]
    ray = rays(x,y)
    table = on_table(ray)
    board = smooth(.5+(ray@EDGE)*F*.45)
    src = PLATE[region].astype(float)
    foreground = np.zeros_like(src)
    shadow = np.zeros_like(src)
    amount = np.zeros_like(x,dtype=float)
    samples = 23
    if solve:
        basis = np.zeros(x.shape+(illumination(np.zeros((1,3))).shape[1],))
    # Quadrature over the shutter interval accounts for the different
    # velocities of the top of the ball, its contact patch and its shadow.
    for dt in ((np.arange(samples)+.5)/samples-.5)*SHUTTER:
        c,angle = trajectory(time+dt)
        opacity, active, normals = intersect(ray,table,board,c)
        cast = shade_table(table,c)
        shadow += ((1-opacity)*board)[...,None]*(cast-1)
        texture = felt(normals,angle)
        contrib = illumination(normals)
        w = opacity[active,None]
        if solve:
            basis[active] += contrib*w
            color = texture
        else:
            color = contrib@coeff+texture
            # Window light becomes stronger as the ball nears the right end.
            gain = (c[0]-C0[0])/.48
            color += gain*np.array([2.,4.,6.])
        foreground[active] += color*w
        amount += opacity
    amount /= samples
    foreground /= samples
    shadow /= samples
    # Replicate rather than wrap samples on the image border.
    def lens(a,sigma):
        padded = np.pad(a,((5,5),(5,5),(0,0)),mode='edge')
        return blur(padded,sigma)[5:-5,5:-5]
    # The plate has already passed through the camera optics. Filter the
    # premultiplied foreground and the transmittance *before* compositing.
    foreground = lens(foreground,1.05)
    alpha = lens(amount[...,None],1.05)
    shadow = lens(shadow,1.05)
    change = foreground+src*(shadow-alpha)
    if solve:
        basis = lens(basis/samples,1.05)
        target = FRAME[region]-src-change
        keep = amount>.17
        a = basis[keep]
        b = target[keep]
        regularizer = np.diag([.002]+[3.]*8+[6.]*9)
        return np.linalg.solve(a.T@a+regularizer,a.T@b)

    # Match the softer colour resolution and fine luminance grain of the shot.
    gray = foreground@[.299,.587,.114]
    chroma = foreground-gray[...,None]
    change += lens(chroma,1.24)-chroma
    rng = np.random.default_rng(1937+index)
    noise = blur(rng.standard_normal(x.shape),.82)*3.25
    result = src+change+alpha*noise[...,None]
    out = PLATE.copy()
    out[region] = np.rint(np.clip(result,0,255)).astype(np.uint8)
    return out


def make_frames():
    coeff = exposure(0)
    frames = [FRAME]
    for i in range(1,SPEC['frames']):
        # Once the sphere has fallen fully behind the table edge, the
        # locked camera sees only the stationary plate.
        t = i/FPS-SHUTTER/2
        c,_ = trajectory(t)
        if t>LEAVE and c@UP+R<LEVEL and project(c)[0]>W:
            frames.extend([PLATE]*(SPEC['frames']-i))
            break
        frames.append(exposure(i,coeff))
    return frames


if __name__ == '__main__':
    frames = make_frames()
    artifact_io.save(frames,ROOT)
