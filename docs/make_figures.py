"""Generate the design figures used in the README (run: python3 docs/make_figures.py).

robot_design.png : top and side views of pusher_bot to scale, with the three objects seated.
bay_strategy.png : the two-leg push strategy and the per-object slots in the bay.
"""

import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
GREY, DARK, BLUE, RED, GREEN, YELLOW = '#d9d9d9', '#404048', '#2f6fdf', '#d93030', '#2e9e3e', '#e8c200'


def arm(yaw_sign):
    """Corners of one plough arm (top view)."""
    cx, cy, L, t = 0.235, 0.14 * yaw_sign, 0.2476, 0.01
    a = 0.8137 * yaw_sign
    c, s = math.cos(a), math.sin(a)
    pts = []
    for lx, ly in ((-L / 2, -t / 2), (L / 2, -t / 2), (L / 2, t / 2), (-L / 2, t / 2)):
        pts.append((cx + c * lx - s * ly, cy + s * lx + c * ly))
    return pts


def robot_top(ax):
    ax.add_patch(Rectangle((-0.17, -0.14), 0.30, 0.28, fc=GREY, ec='k', lw=1, label='chassis'))
    for y in (0.15, -0.18):
        ax.add_patch(Rectangle((-0.05, y), 0.10, 0.03, fc='k'))
    ax.add_patch(Rectangle((0.14, -0.05), 0.01, 0.10, fc=DARK))
    for sgn in (1, -1):
        ax.add_patch(Polygon(arm(sgn), fc=DARK))
    ax.add_patch(Circle((-0.10, 0), 0.035, fc='#555', ec='k', lw=0.5))
    ax.text(-0.10, 0.05, 'lidar', ha='center', fontsize=7)
    ax.add_patch(Rectangle((-0.15, -0.03), 0.03, 0.06, fc='#555'))
    ax.text(-0.15, -0.08, 'camera', ha='center', fontsize=7)
    ax.add_patch(Rectangle((-0.17, -0.2335), 0.494, 0.467, fill=False, ls='--', ec='#888'))
    ax.add_patch(Rectangle((-0.17 - 0.003, -0.25), 0.5, 0.5, fill=False, ls=':', ec='#1a7fd0'))


def figure_design():
    fig, (top, side) = plt.subplots(1, 2, figsize=(12, 5.2))
    # --- top view with each object seated
    robot_top(top)
    top.add_patch(Circle((0.45, 0), 0.30, fc=BLUE, alpha=0.25, ec=BLUE, label='large sphere r=0.30 (seated)'))
    top.add_patch(Circle((0.25, 0), 0.10, fc=RED, alpha=0.5, ec=RED, label='small sphere / cylinder r=0.10 (seated)'))
    top.annotate('93° V centres\nround objects', (0.27, 0.17), (0.42, 0.34), fontsize=8,
                 arrowprops=dict(arrowstyle='->', lw=0.8))
    top.text(0.08, -0.29, 'footprint 0.494 × 0.467 m (dashed)\nstart pad 0.5 × 0.5 m (dotted)', fontsize=8)
    top.set_xlim(-0.3, 0.8)
    top.set_ylim(-0.38, 0.42)
    top.set_aspect('equal')
    top.set_title('Top view (x forward)')
    top.legend(loc='upper left', fontsize=7)
    top.set_xlabel('x (m)')
    top.set_ylabel('y (m)')

    # --- side view
    side.add_patch(Rectangle((-0.17, 0.04), 0.30, 0.10, fc=GREY, ec='k'))
    side.add_patch(Circle((0, 0.05), 0.05, fc='k'))
    side.add_patch(Polygon([(0.14, 0.01), (0.32, 0.01), (0.32, 0.16), (0.14, 0.16)], fc=DARK, alpha=0.9))
    side.add_patch(Rectangle((-0.112, 0.14), 0.024, 0.27, fc='#555'))
    side.add_patch(Rectangle((-0.135, 0.41), 0.07, 0.04, fc='#555'))
    side.add_patch(Rectangle((-0.165, 0.14), 0.02, 0.44, fc='#555'))
    side.add_patch(Rectangle((-0.15, 0.565), 0.03, 0.03, fc='#555'))
    side.plot([-0.135, 0.9], [0.58, 0.58 - 1.035 * math.tan(0.5)], color='#888', lw=0.8, ls='--')
    side.text(-0.12, 0.62, 'camera, 29° down', fontsize=8, color='#555')
    side.plot([-0.6, 1.1], [0.43, 0.43], color='#e07020', lw=0.8, ls=':')
    side.text(0.62, 0.445, 'lidar plane 0.43 m', fontsize=8, color='#e07020')
    side.plot([-0.6, 1.1], [0.5, 0.5], color='k', lw=0.6, ls='-.')
    side.text(0.62, 0.515, 'bay wall top 0.50 m', fontsize=8)
    side.add_patch(Circle((0.45, 0.30), 0.30, fc=BLUE, alpha=0.2, ec=BLUE))
    side.add_patch(Rectangle((0.15, 0.0), 0.2, 0.4, fc=GREEN, alpha=0.3, ec=GREEN))
    side.annotate('cylinder pushed at ≤0.16 m,\nbelow its CoM (0.2 m): no tipping', (0.33, 0.20), (0.78, 0.30), fontsize=7,
                  arrowprops=dict(arrowstyle='->', lw=0.8))
    side.annotate('plough 0.01–0.16 m: small\nsphere cannot pass under', (0.32, 0.04), (0.78, 0.10),
                  fontsize=7, arrowprops=dict(arrowstyle='->', lw=0.8))
    side.axhline(0, color='k', lw=1)
    side.set_xlim(-0.3, 1.35)
    side.set_ylim(-0.02, 0.7)
    side.set_aspect('equal')
    side.set_title('Side view')
    side.set_xlabel('x (m)')
    side.set_ylabel('z (m)')
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'robot_design.png'), dpi=130)


def figure_strategy():
    fig, ax = plt.subplots(figsize=(7, 7))
    for x0, y0, w, h in ((-0.6, 1.6, 0.1, 1.3), (0.5, 1.6, 0.1, 1.3), (-0.6, 2.8, 1.2, 0.1)):
        ax.add_patch(Rectangle((x0, y0), w, h, fc='#777'))
    ax.add_patch(Rectangle((-0.5, 1.55), 1.0, 0.1, fc=YELLOW))
    ax.add_patch(Rectangle((-0.25, -2.85), 0.5, 0.5, fc='#9cc8ec', alpha=0.6))
    ax.text(0.3, -2.6, 'start pad', fontsize=8)
    # slots
    ax.add_patch(Circle((0, 2.42), 0.3, fc=BLUE, alpha=0.3, ec=BLUE))
    ax.add_patch(Circle((-0.22, 1.85), 0.1, fc=RED, alpha=0.5, ec=RED))
    ax.add_patch(Circle((0.22, 1.85), 0.1, fc=GREEN, alpha=0.5, ec=GREEN))
    ax.text(0.65, 2.4, 'slots:\nlarge sphere at back,\nsmall objects in front', fontsize=8)
    # example: large sphere from its default position
    ox, oy = 2.2, 0.0
    ax.add_patch(Circle((ox, oy), 0.3, fc=BLUE, alpha=0.6))
    ax.annotate('', (0, 0.7), (ox, oy), arrowprops=dict(arrowstyle='->', color='m', lw=2))
    ax.annotate('', (0, 2.42), (0, 0.7), arrowprops=dict(arrowstyle='->', color='m', lw=2))
    ax.plot([0], [0.7], 'mo')
    ax.text(-1.55, 0.62, 'stage point\n(0.9 m in front)', fontsize=8, color='m')
    ax.text(1.2, 0.45, 'leg 1', color='m')
    ax.text(0.05, 1.2, 'leg 2\n(straight in)', color='m', fontsize=9)
    u = ((0 - ox), (0.7 - oy))
    n = math.hypot(*u)
    px, py = ox - u[0] / n * 0.7, oy - u[1] / n * 0.7
    ax.plot([px], [py], 'ks')
    ax.text(px + 0.1, py - 0.15, 'pre-push pose', fontsize=8)
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3.1)
    ax.set_aspect('equal')
    ax.grid(alpha=0.3)
    ax.set_title('Push strategy (world frame, large sphere from its default position)')
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, 'bay_strategy.png'), dpi=110)


if __name__ == '__main__':
    figure_design()
    figure_strategy()
    print('figures written to', HERE)
