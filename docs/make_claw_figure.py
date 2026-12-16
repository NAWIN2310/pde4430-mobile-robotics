"""Top view of the claws and fingertips in each mode, with footprint numbers (regenerates docs/claw_states.png).

    xacro pde4430_robot/urdf/pusher_bot.urdf.xacro > /tmp/robot.urdf
    python3 docs/make_claw_figure.py /tmp/robot.urdf docs/claw_states.png
"""
import math, sys, xml.etree.ElementTree as ET
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle

r = ET.parse(sys.argv[1]).getroot()
joints = {j.find('child').get('link'): j for j in r.findall('joint')}

def T(xyz, rpy):
    x, y, z = xyz; R, P, Y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(R), math.sin(R), math.cos(P), math.sin(P), math.cos(Y), math.sin(Y)
    m = np.eye(4)
    m[:3, :3] = [[cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr], [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr], [-sp, cp*sr, cp*cr]]
    m[:3, 3] = [x, y, z]
    return m

def parse(o):
    if o is None: return (0, 0, 0), (0, 0, 0)
    xyz = tuple(map(float, (o.get('xyz') or '0 0 0').split())); rpy = tuple(map(float, (o.get('rpy') or '0 0 0').split()))
    return xyz, rpy

def link_tf(name, q):
    if name not in joints: return np.eye(4)
    j = joints[name]; xyz, rpy = parse(j.find('origin'))
    m = link_tf(j.find('parent').get('link'), q) @ T(xyz, rpy)
    if j.get('type') == 'revolute':
        ax = tuple(map(float, j.find('axis').get('xyz').split()))
        m = m @ T((0, 0, 0), (0, 0, ax[2] * q.get(j.get('name'), 0.0)))
    return m

def footprint(q):
    pts = []; polys = []
    for l in r.findall('link'):
        for c in l.findall('collision'):
            g = c.find('geometry'); xyz, rpy = parse(c.find('origin'))
            m = link_tf(l.get('name'), q) @ T(xyz, rpy)
            if g.find('box') is not None:
                sx, sy, sz = map(float, g.find('box').get('size').split())
                corners = [m @ np.array([a*sx/2, b*sy/2, cz*sz/2, 1]) for a in (-1, 1) for b in (-1, 1) for cz in (-1, 1)]
                xy = [(p[0], p[1]) for p in corners]; pts += xy
                polys.append((l.get('name'), [xy[0], xy[2], xy[6], xy[4]]))
            elif g.find('cylinder') is not None:
                rad = float(g.find('cylinder').get('radius')); p = m[:3, 3]
                ax = m[:3, 2]
                if abs(ax[2]) > 0.9:   # vertical cylinder: circle in top view
                    pts += [(p[0]+rad*math.cos(t), p[1]+rad*math.sin(t)) for t in np.linspace(0, 2*math.pi, 24)]
                else:                  # wheel: approximate by its box
                    L = float(g.find('cylinder').get('length'))
                    pts += [(p[0]+a*rad, p[1]+b*L/2) for a in (-1, 1) for b in (-1, 1)]
            elif g.find('sphere') is not None:
                rad = float(g.find('sphere').get('radius')); p = m[:3, 3]
                pts += [(p[0]+rad*math.cos(t), p[1]+rad*math.sin(t)) for t in np.linspace(0, 2*math.pi, 16)]
    a = np.array(pts)
    return a[:, 0].min(), a[:, 0].max(), a[:, 1].min(), a[:, 1].max(), polys

# mode: (claw angle, fingertip angle). Fingertips stay folded (0) except for the large sphere.
STATES = {'fold': (0.0, 0.0), 'open': (1.60, 0.0), 'grip': (0.10, 0.0), 'guide': (1.33, 0.0),
          'release': (0.90, 0.0), 'cage': (1.33, 3.68), 'unhook': (1.33, 3.35)}
fig, axs = plt.subplots(2, 4, figsize=(16, 8.4))
axs = axs.ravel()
axs[-1].axis('off')   # 7 modes in a 2 x 4 grid
for ax, (name, (th, fg)) in zip(axs, STATES.items()):
    q = {'left_claw_joint': th, 'right_claw_joint': th, 'left_finger_joint': fg, 'right_finger_joint': fg}
    x0, x1, y0, y1, polys = footprint(q)
    print(f'{name:7s} claw={th:.2f} finger={fg:.2f}  x {x0:+.3f}..{x1:+.3f} ({x1-x0:.3f})  y {y0:+.3f}..{y1:+.3f} ({y1-y0:.3f})')
    for lname, poly in polys:
        col = '#e08a00' if 'finger' in lname else '#d93030' if 'claw' in lname else ('#404048' if lname == 'pusher' else '#cccccc')
        ax.add_patch(Polygon(poly, fc=col, ec='k', lw=0.5, alpha=0.9))
    if name in ('grip', 'release'):          # small sphere / cylinder
        ax.add_patch(Circle((0.25, 0), 0.10, fc='#2e9e3e', alpha=0.5))
    if name in ('guide', 'open', 'cage', 'unhook'):   # large sphere
        ax.add_patch(Circle((0.45, 0), 0.30, fc='#2f6fdf', alpha=0.25))
    if name == 'fold':
        ax.add_patch(plt.Rectangle((x0, -0.25), 0.5, 0.5, fill=False, ls=':', ec='#1a7fd0'))
    ax.set_title(f'{name}: claws {th:.2f} rad' + (f', fingertips {fg:.2f} rad' if fg else '')); ax.set_aspect('equal'); ax.set_xlim(-0.3, 0.8); ax.set_ylim(-0.45, 0.45); ax.grid(alpha=0.3)
fig.text(0.79, 0.25, 'red: claw\norange: fingertip\n(fingertips swing out\nfor the large sphere only)', fontsize=12, va='center')
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=110)
