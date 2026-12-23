"""Render the mirror experiment in the camera coordinates of the supplied shot."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import artifact_io


def smooth(x):
    u = np.clip(x, 0., 1.)
    return u*u*(3.-2.*u)


def gauss(distance, width):
    return np.exp(-0.5 * (distance / width)**2)


def profile(r, values):
    # Vertical cross sections measured on the incoming ray in output pixels.
    offsets = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 65, 85, 115, 156]
    return np.interp(r, offsets, values).astype(np.float32)


def render(first, count, fps):
    # Center of the original laser spot and direction of the projected normal.
    cx, cy = 667., 463.2
    height, width = first.shape[:2]
    x = np.arange(width, dtype=np.float32)
    # The same camera projection on both sides of the normal. With the
    # direction T into the mirror and N upward, R = T - 2 (T.N) N.
    # Fit the slight optical distortion using the ridge on the incident side.
    s = np.abs(x-cx)
    center = cy - s*(.562198 - .000040869*s)
    rows = np.arange(height, dtype=np.float32)[:, None]
    roi = ((abs(rows-center)<157) | ((s<17) & (rows>36) & (rows<cy)))
    iy, ix = np.nonzero(roi)
    u = ix.astype(np.float32) - cx
    v = iy.astype(np.float32) - cy
    d = np.abs(u)
    q = iy.astype(np.float32) - center[ix]
    base = first[iy, ix].astype(np.float32)

    # Photographic response differs against the black field and the silver
    # surface. Retain the bevel and underlying texture through the light.
    silver = smooth((base[:,1]-27.)/76.)
    a = np.abs(q)
    air = profile(a, [1, .997, .989, .962, .921, .851, .76, .558, .416, .319, .232,
                      .157, .113, .088, .058, .042, .028, .017, .007, 0])
    far = profile(a, [1, .999, .998, .991, .978, .938, .843, .612, .448, .336, .242,
                      .166, .121, .095, .067, .047, .030, .017, .007, 0])
    air += (far-air)*smooth((d-300.)/370.)
    glass = profile(a, [1, .987, .967, .87, .744, .595, .451, .27, .182, .133, .087,
                        .05, .031, .018, .01, .006, .002, .0005, 0, 0])
    near = profile(a, [1, .968, .867, .73, .57, .436, .346, .218, .155, .11, .073,
                       .044, .029, .02, .01, .006, .002, .0005, 0, 0])
    glass += (near-glass)*(1.-smooth((d-15.)/190.))
    beam = air + (glass-air)*silver
    reflected = np.empty_like(base)
    reflected[:,0] = (223. + 13.*silver - .985*base[:,0]) * beam
    reflected[:,1] = (1-silver)*(11.*gauss(q, 3.9)-2.2*gauss(q, 16.)) - silver*8.*gauss(q, 4.5)
    reflected[:,2] = (1-silver)*(19.*gauss(q, 6.5)+3.*gauss(q, 20.)) + silver*10.*gauss(q, 5.7)
    fine = gauss(q, .64)*(1.-smooth((d-13.)/68.))
    reflected[:,1:] += fine[:,None]*np.array([20.,19.], np.float32)
    reflected *= smooth(u/5.)[:,None]

    # Laser scatter at the contact. A small, bright focal core, mild lens
    # bloom, and a short caustic along the existing glint in the glass.
    r = np.hypot(u, v)
    star = gauss(u, .62)*gauss(v, 6.5) + gauss(v, .65)*gauss(u, 5.8)
    star += .42*(gauss(v-u, 1.)+gauss(v+u, 1.))*gauss(r, 5.)
    glint = gauss(u, 2.8)*gauss(v-10., 10.)*smooth(v/6.)
    spot = np.zeros_like(base)
    for strength, color in [
        (gauss(r, 17.), [12, -2, 0]),
        (gauss(r, 6.), [19, 4, 5]),
        (glint, [20, -3, 1]),
        (star, [10, 14, 12]),
        (gauss(r, 2.85), [33, 44, 32]),
        (gauss(r, 1.42), [40, 101, 99])
    ]:
        spot += strength[:,None]*np.array(color,np.float32)

    # The normal is an optical construction line, distinguishable from the
    # continuous rays even where it crosses the bright part of the mirror.
    select = (d<17.) & (-v>2.) & (-v<424.)
    nx, ny = d[select], -v[select]
    dy = np.abs(ny-16.-21.*np.clip(np.rint((ny-16.)/21.),0.,18.))
    dash_dist = np.hypot(nx, np.maximum(0., dy-5.45))
    core = smooth((1.93-dash_dist)/1.44)
    edge = gauss(dash_dist, 2.1)
    halo = gauss(dash_dist, 4.1)

    # A stationary laser with low-amplitude power variations and slowly
    # changing scatter. These affect the two legs coherently at the spot.
    intensity = beam*(1.-.68*beam)
    scale = (201.-78.*silver)*intensity
    mod = np.column_stack([scale, beam*(9.-7.*silver), beam*12.])
    phase = u*.024 + q*.094
    phase2 = u*.061 - q*.05
    result = [first]
    for i in range(1, count):
        t = i/fps
        frame = first.copy()
        # Fast exposure of the outgoing path, then reveal the normal.
        if i < 8:
            onset = smooth(i/5.)
            on = onset*(.35+.65*smooth((i-4.3*d/(width-cx))/2.7))
            lit = base + reflected*on[:,None]
        else:
            onset = 1.
            on = 1.
            lit = base + reflected

        power = (.059*np.sin(4.14*t) + .032*np.sin(6.76*t+.18)
                 + .015*np.sin(13.61*t) + .009*np.sin(22.43*t))
        haze = .043*np.sin(phase-2.48*t) + .024*np.sin(phase2+3.42*t)
        variation = (power+haze)*smooth(i/6.)
        if i<8:
            variation *= np.where(u>0., on, 1.)
        lit += mod*variation[:,None]
        sparkle = (1. + 1.53*power + .048*np.sin(16.*t) + .25*gauss(t-.20,.07))
        lit += spot*(smooth(i/3.)*sparkle)
        if i >= 4:
            alpha = smooth((i-3.-ny*.024)/6.)
            line = lit[select]
            line *= (1.-.34*edge*alpha)[:,None]
            line += (halo*alpha)[:,None]*np.array([7.,21.,26.],np.float32)
            line += (.965*core*alpha)[:,None]*(np.array([184.,239.,255.],np.float32)-line)
            lit[select] = line
        frame[iy, ix] = np.clip(np.rint(lit),0,255).astype(np.uint8)
        result.append(frame)
    return result


def main():
    case_dir = Path(__file__).resolve().parent
    spec = json.loads((case_dir/'task_spec.json').read_text())
    with Image.open(case_dir/'first_frame.png') as source:
        first = np.asarray(source.convert('RGB').resize(
            (spec['width'], spec['height']), Image.Resampling.LANCZOS))
    frames = render(first, spec['frames'], spec['fps'])
    artifact_io.save(frames, case_dir)


if __name__ == '__main__':
    main()
