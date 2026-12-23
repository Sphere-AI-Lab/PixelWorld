"""Reconstruct the ice-plane motion of the two stones and render a slower shot."""
from pathlib import Path
import cv2
import numpy as np
import artifact_io

ROOT = Path(__file__).resolve().parent
# The working strip includes the full extent of the shadows and reflections.
TOP, BOTTOM = 285, 470
SPEED_RATIO = 0.30
CX = 639.5
# Perspective along the tee line, in reciprocal image pixels, from the
# foreshortening of the concentric circles and the slope of the line.
K = 0.000084


def ground(x):
    return (x - CX) / (1 + K*(x - CX))


def project(u):
    return CX + u/(1 - K*u)


def sample(a, x, y):
    return cv2.remap(a, x.astype(np.float32), y.astype(np.float32),
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def track(strip, side):
    # Refine coarse locations by aligning the body and handle to frame one.
    x0, y0 = [(238.5,341.), (1068.,392.)][side]
    y0 -= TOP
    Y,X = np.mgrid[-20:21,-27:28]
    inner = (((X/21)**2 + ((Y+2)/12)**2 < 1) |
             ((X/10)**2 + ((Y+13)/5)**2 < 1) |
             ((abs(X)<24) & (Y>=-5) & (Y<6)))
    ref = sample(strip[0], x0+X, y0+Y)
    points = [[x0,y0]]
    for i, frame in enumerate(strip[1:39], 1):
        # Approximate position from the displacement in the inspection frames.
        x = project(ground(x0) + (1-2*side)*10.3*i)
        y = y0 + .063*(x-x0)
        zoom = (1+K*(x-CX))/(1+K*(x0-CX))
        for _ in range(10):
            patch = sample(frame, x+zoom*X, y+zoom*Y)
            r = (ref-patch)[inner].ravel()
            dx = ((patch[:,2:]-patch[:,:-2])*.5)[inner[:,1:-1]]
            dy = ((patch[2:]-patch[:-2])*.5)[inner[1:-1]]
            jac = np.stack([dx.ravel(),dy.ravel()])
            wj = jac / np.sqrt(1+(r/13)**2)
            step = np.linalg.solve(wj@jac.T, wj@r) * zoom
            x,y = np.array([x,y])+np.clip(step,-1.,1.)
            if np.linalg.norm(step)<.015:
                break
        points.append([x,y])
    return np.array(points)


def fit_motion(tracks):
    # Equal-and-opposite motion in the ice plane. Taking half the separation
    # cancels common shifts of the registration points. Time is in frames.
    t = np.arange(tracks.shape[1])
    left,right = ground(tracks[:,:,0])
    dist = (right-left)/2
    half_drag, minus_v, intercept = np.polyfit(t,dist,2)
    print('Approach speed and deceleration:',-minus_v,2*half_drag)
    return -minus_v, 2*half_drag


def clean_ice(strip, tracks):
    # Start with the original still rink. Both starting locations are clear
    # in frame 22. Feather that patch into the frame outside the light spill.
    bg = strip[0].copy()
    for x,y in tracks[:,0]:
        yi,xi = np.mgrid[:bg.shape[0],:bg.shape[1]]
        r = np.hypot((xi-x)/86,(yi-y-7)/60)
        a = np.clip((1-r)*4,0,1)[...,None]
        bg += a*(strip[21]-bg)
    return bg


def transmission(strip, bg, points):
    # A patch in stone-local coordinates sees a sequence of very different
    # backgrounds. Regress the changing RGB values against the unobscured ice
    # to measure how much of the field shows through at each part of the rim.
    Y,X = np.mgrid[-52:63,-79:80]
    obs,plates = [],[]
    for frame,(x,y) in zip(strip[:29], points):
        zoom = (1+K*(x-CX))
        u,v = x+zoom*X, y+zoom*Y
        obs.append(sample(frame,u,v))
        plates.append(sample(bg,u,v))
    obs,plates = np.array(obs),np.array(plates)
    # Remove slow linear changes in illumination along the path.
    def centered(stack):
        z = stack-stack.mean(0)
        t = np.linspace(-1,1,len(stack),dtype='f')[:,None,None,None]
        return z-t*(z*t).sum(0)/(t*t).sum()
    a,b = centered(obs),centered(plates)
    slope = (a*b).sum((0,3))/(b*b).sum((0,3)).clip(1)
    # Away from the contour, make the stone opaque and the ice transparent.
    slope = np.clip((slope-.035)/.93,0,1)
    slope = cv2.GaussianBlur(slope,(3,3),.55)
    slope[(X/21)**2 + ((Y+1)/12)**2 < 1] = 0.
    slope[(abs(X)>27)|(Y>20)|(Y<-23)] = 1.
    return slope


def render_stone(strip, bg, points, speed, drag, side, count):
    # Solve for the distance reached on each new frame under unchanged
    # sliding friction. Locate that distance in the pre-impact source path.
    t = np.arange(count)
    travel = SPEED_RATIO*speed*t - .5*drag*t*t
    source_time = 2*travel / (speed+np.sqrt(speed*speed-2*drag*travel))
    assert source_time[-1] < 28.
    x0,y0 = points[0]
    slope = np.polyfit(*points.T, 1)[0]
    xs = project(ground(x0) + (1-2*side)*travel)
    ys = y0+slope*(xs-x0)
    print('Final position',xs[-1],ys[-1]+TOP,'source time',source_time[-1])
    T = transmission(strip, bg, points)
    for i in range(count):
        x,y = xs[i],ys[i]
        scale = 1+K*(x-CX)
        row,col = int(round(y)),int(round(x))
        box = np.s_[row-45:row+57,col-72:col+73]
        base = bg[box]
        Y,X = np.mgrid[box]
        X,Y = (X-x)/scale, (Y-y)/scale
        tau = sample(T, X+79, Y+52).clip(0,1)[...,None]
        # Blend two registered exposures. Compensate for the background in
        # both, so the rings and tee line stay stationary even under the rim.
        a = int(source_time[i])
        f = source_time[i]-a
        layers = []
        for j in (a,a+1):
            sx,sy = points[j]
            s = 1+K*(sx-CX)
            u,v = sx+s*X,sy+s*Y
            layers.append((sample(strip[j],u,v),sample(bg,u,v)))
        (c0,b0),(c1,b1) = layers
        # At a sharp colour boundary, estimate the local change in reflected
        # light from the two exposures as well as the overall opacity.
        db = b1-b0
        corr = (((c1-c0)-tau*db)*db).sum(2,keepdims=True)
        tau = tau + np.clip(corr/(1800+(db*db).sum(2,keepdims=True)),-.20,.20)
        c = (1-f)*c0+f*c1 + tau*(base-((1-f)*b0+f*b1))
        # Smoothly taper the very outer edge of the patch into the clear ice.
        radius = np.hypot(X/69,(Y-6)/48)
        weight = np.clip((1.-radius)*3,0,1)[...,None]
        yield box, np.clip(np.rint(base+weight*(c-base)),0,255).astype('uint8')


def main():
    frames = np.load(ROOT/'source_pixels.npz')['rgb']
    strip = frames[:39,TOP:BOTTOM].astype(np.float32)
    tracks = np.stack([track(strip,j) for j in range(2)])
    v,d = fit_motion(tracks)
    bg = clean_ice(strip,tracks)
    stones = [render_stone(strip,bg,tracks[j],v,d,j,len(frames)) for j in range(2)]
    frames[1:] = frames[0]
    for i,pair in enumerate(zip(*stones)):
        if i == 0:
            continue
        field = frames[i,TOP:BOTTOM]
        field[:] = np.rint(bg).astype(np.uint8)
        for box,patch in pair:
            field[box] = patch
    artifact_io.save(frames, ROOT)


if __name__ == '__main__':
    main()
