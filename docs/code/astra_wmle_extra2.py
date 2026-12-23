"""Render the locked shot of a laser crossing an air-water boundary."""
from pathlib import Path
import json
import math
import numpy as np
from PIL import Image
import artifact_io


def gaussian(x, sigma):
    return np.exp((-0.5 / sigma**2) * x**2)


def illuminated(image):
    # Work in pixel-edge coordinates. The sides of the barrel have a
    # horizontal run of one pixel for each two pixels down the image.
    scale = image.shape[1] / 2048
    x0, y0 = 322.0 * scale, 374.6 * scale
    surface, floor = 586.8 * scale, 1037.0 * scale
    air = math.atan(0.5)
    water = math.asin(1.00027 / 1.332 * math.sin(air))
    xi = x0 + (surface - y0) * math.tan(air)
    xf = xi + (floor - surface) * math.tan(water)

    # Supersample just the area lit by the laser. The two signed distances
    # share the same origin and change direction exactly at the surface.
    left, top = int(x0)-36, int(y0)-32
    right, bottom = int(xf)+40, int(floor)+20
    roi = np.s_[top:bottom, left:right]
    h, w = bottom-top, right-left
    s = 5
    y = top + (np.arange(h*s,dtype='f')[:,None]+0.5)/s
    x = left + (np.arange(w*s,dtype='f')[None,:]+0.5)/s
    u, v = x-xi, y-surface
    wet = v >= 0
    d = np.where(wet, u*math.cos(water)-v*math.sin(water),
                      u*math.cos(air)-v*math.sin(air))
    axial = (x-x0)*math.sin(air)+(y-y0)*math.cos(air)
    segment = (axial >= 0) & (y <= floor)

    # Scattering along the path with fine stationary variation in density.
    rng = np.random.default_rng(1332)
    grains = rng.normal(0,0.036,(h,w)).astype('f')
    grains += rng.exponential(0.034,(h,w)).astype('f') - 0.034
    scatter = np.repeat(np.repeat(1+grains,s,axis=0),s,axis=1)
    flux = np.where(wet, 1.14*np.exp(-0.00048*v), 0.90).astype('f')
    width = np.where(wet, 0.91+v*0.00033, 0.85+axial*0.00036).astype('f')
    core = gaussian(d,width) * segment * flux * scatter
    halo = (0.33*gaussian(d,2.05)+0.088*gaussian(d,4.8)) * segment * flux

    # Near-field glow at the lens, and scattering on each horizontal
    # surface. Grazing views of the spots project to narrow ellipses.
    radius = np.hypot(x-x0,y-y0)
    lens = gaussian(radius,1.72)
    rim = gaussian(np.hypot((x-x0)*math.cos(air)-(y-y0)*math.sin(air),
                            0.83*axial),4.0)
    contact = gaussian(u,2.55)*gaussian(v,0.86)
    foot = gaussian(x-xf,3.30)*gaussian(y-floor,0.95)
    halo += (2.4*rim + 0.45*gaussian(radius,8.0) +
             0.92*gaussian(u,5.1)*gaussian(v,1.35) +
             0.23*gaussian(u,7.1)*gaussian(v,4.6) +
             1.45*gaussian(x-xf,6.5)*gaussian(y-floor,1.60) +
             0.52*gaussian(x-xf,9.6)*gaussian(y-floor,3.7))
    core += (1.9*lens + 0.85*contact + 1.25*foot) * scatter
    # Bright highlights are confined to the center of the beam and spots.
    glint = (0.255*gaussian(d,0.375)*flux*scatter**2*segment +
             0.89*gaussian(radius,1.21) +
             0.48*gaussian(u,1.9)*gaussian(v,0.60) +
             0.61*gaussian(x-xf,2.3)*gaussian(y-floor,0.59))

    # The dashed guide is centered on the junction. Leave the central
    # few pixels clear so the waterline and the laser remain visible.
    along = np.abs(v)-6.5
    dash_y = np.abs(along-12*np.clip(np.round(along/12),0,8))
    edge = np.hypot(np.maximum(np.abs(u)-0.42,0),np.maximum(dash_y-3.0,0))
    ink = 0.94*(edge<0.47)
    outline = 0.56*gaussian(edge,1.06)
    def sample(arr):
        return arr.reshape(h,s,w,s).mean(axis=(1,3))
    guide = sample(ink+(1-ink)*outline)
    white = sample(ink)
    shadow = guide-white
    # Compress red smoothly toward saturation while retaining the local
    # background texture and a fine, warm core inside the red beam.
    bg = image[roi].astype('f')
    transmission = sample(np.exp(-4.8*core-halo))
    chroma = sample(np.exp(-2.38*core-0.12*halo))
    light = sample(glint)
    lit = np.empty_like(bg)
    lit[...,0] = 255 - (255-bg[...,0])*transmission
    for channel, pedestal, gain in ((1,13,175),(2,12,146)):
        lit[...,channel] = pedestal + (bg[...,channel]-pedestal)*chroma + gain*light
    guide_change = ((np.array([249,252,252],dtype='f')-lit)*white[...,None] +
                    (np.array([27,38,42],dtype='f')-lit)*shadow[...,None])
    return roi, lit, guide_change


def render(img, spec):
    roi, beam, guide = illuminated(img)
    start = round(0.875*spec['fps'])
    frames = [img]*start
    # One partial exposure as the laser turns on. Both paths become
    # visible at once. Fade in the guide without changing its position.
    for age in range(8):
        on = 0.68 if age == 0 else 1.0
        t = np.clip((age-1)/6,0,1)
        view = img.copy()
        patch = (1-on)*img[roi] + on*beam + (t*t*(3-2*t))*guide
        view[roi] = np.clip(np.rint(patch),0,255).astype(np.uint8)
        frames.append(view)
    frames.extend([frames[-1]]*(spec['frames']-len(frames)))
    return frames


def main():
    case_dir = Path(__file__).resolve().parent
    spec = json.loads((case_dir/'task_spec.json').read_text())
    with Image.open(case_dir/'first_frame.png') as source:
        base = np.array(source.convert('RGB').resize(
            (spec['width'],spec['height']), Image.Resampling.LANCZOS))
    frames = render(base, spec)
    artifact_io.save(frames, case_dir)


if __name__ == '__main__':
    main()
