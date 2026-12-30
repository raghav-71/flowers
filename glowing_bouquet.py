import numpy as np
from numpy import sin, cos, pi, clip, sqrt, exp
from PIL import Image, ImageFilter
from matplotlib.colors import to_rgb

W, H = 640, 800            # picture size
FRAMES, FPS = 240, 30      # one full turn = 8 seconds
GLOW = 1.0                 # raise to 1.5 for more glow
SAVE_GIF = False           # True also saves bouquet.gif

C = ['#ff4d88', '#ffe8c8', '#c22e68']
GOLD, SNOW = '#ffc777', '#fff3e0'
def turn(x, y, z, a, e=0):
    x, z = x*cos(e) + z*sin(e), z*cos(e) - x*sin(e)
    return (x*cos(a) - y*sin(a),
            x*sin(a) + y*cos(a), z)
def shape(bloom=1): # every grid point = a light
    s, q = np.mgrid[0:1:24j, -1:1:21j]
    out = []
    for k in range(10): # roses
        a, e = 2.4*k - 1.2, .74*sqrt(k/10)
        size = 1.12 - .035*k
        for j in range(24): # petals
            f = j / 24
            R = (.04 + .36*f*bloom) * (.4 + .6*s**.6)
            R = R + .17*f*bloom*s**5
            R = R + .02*f*s**4*cos(9*q + j)
            z = (.56 - .2*f)*s*(1 - .24*abs(q)**1.6)
            z = z - .14*f - .1*f*bloom*s**7
            t = 2.4*j + q*(1.05 - .25*f)
            p = (size*R*cos(t), size*R*sin(t),
                 1.85 + size*z)
            out.append((*turn(*p, a, e), C[k % 2]))
    for k in range(16): # leaves
        w = .13 * sin(pi*s**.8)
        p = turn(.5*s, q*w, 1.75 + .35*s - .1*abs(q), k)
        out.append((*turn(*p, 2.4*k, .55 + .02*k), GOLD))

    m, c = np.mgrid[0:1:7j, 0:2*pi:7j]
    for k in range(260): # tiny blossoms
        g = k // 10
        p = (.13*sin(4*k), .13*cos(7*k), 2.3 + .13*sin(9*k))
        r = .016 * sin(pi*m)
        p = p[0] + r*cos(c), p[1] + r*sin(c), p[2] + .035*m
        out.append((*turn(*p, 2.4*g + .7,
                      .92*sqrt(g/26)), SNOW))
    h, c = np.mgrid[-1:1:120j, 0:2*pi:150j] # paper
    r = .09 + 1.12*clip(h, 0, 1) + .36*clip(-h, 0, 1)
    lip = 1.22 - .5*exp(-4*(1 + sin(c)))
    z = np.where(h > 0, h*lip, 1.15*h)
    r = r * (1 + .05*abs(h)*cos(16*c))
    out.append((r*cos(c), r*sin(c), z, C[2]))

    t, w = np.mgrid[0:2*pi:150j, -1:1:13j] # bow
    out.append((.68*sin(t), .1*w - .24 - .1*sin(t)**2,
                .27*sin(2*t) + .09*w + .03, SNOW))

    for side in (-1, 1):
        u = t / (2*pi)
        out.append((side*(.5*u + .1*sin(5*u)) + .08*w,
                    -.27 - .12*sin(4*u) + .03*w, -1.05*u, SNOW))

    t, w = np.mgrid[0:1:420j, 0:1:2j] # fairy lights
    a, R = 5.2*pi*t, 1.18 + .42*sin(5*t + .4)
    out.append((R*cos(a), R*sin(a),
                -1.15 + 3.75*t + .004*w, GOLD))
    return out


def points(bloom):
    pts, col, lit = [], [], []
    for X, Y, Z, c in shape(bloom):
        P = np.stack(np.broadcast_arrays(X, Y, Z), -1)
        edge = np.full(P.shape[:2], .62)   # petal edges shine more
        edge[-1] = edge[:, 0] = edge[:, -1] = 1
        pts.append(P.reshape(-1, 3))
        lit.append(edge.ravel())
        col.append(np.tile(to_rgb(c), (edge.size, 1)))
    pts, col, lit = map(np.concatenate, (pts, col, lit))
    col = np.clip(col*lit[:, None] + .2*(lit[:, None] == 1), 0, 1)
    return pts, col


def blur(img, radius, shrink):
    small = img.resize((W//shrink, H//shrink), Image.BILINEAR)
    small = small.filter(ImageFilter.GaussianBlur(radius))
    big = small.resize((W, H), Image.BICUBIC)
    return np.asarray(big, np.float32) / 255


rng = np.random.default_rng(7)
stars = rng.random((160, 3))                        # x, y, phase
phase = None
lights = 420*2                                      # last points = fairy lights


def render(i):
    global phase
    u = i / FRAMES                                  # 0..1, loops perfectly
    pts, col = points(.94 + .06*sin(2*pi*u))        # flowers breathe
    if phase is None:
        phase = rng.random(len(pts))

    a, e = 2*pi*u, np.radians(22)
    X, Y, Z = pts.T
    x, y = X*cos(a) - Y*sin(a), X*sin(a) + Y*cos(a)
    up = Z*cos(e) + y*sin(e)
    depth = Z*sin(e) - y*cos(e)                     # bigger = nearer

    scale = H / 5.3
    px = W/2 + x*scale
    py = H/2 - (up - .75)*scale

    twinkle = .88 + .22*sin(2*pi*(4*u + phase))
    shade = clip(.9 + .16*depth, .55, 1.12)
    rgb = clip(col*(twinkle*shade)[:, None], 0, 1)

    order = np.argsort(depth)                       # far first, near on top
    img = np.zeros((H, W, 3), np.float32)
    for dx, dy, k in ((0, 0, 1), (1, 0, .6), (0, 1, .6), (1, 1, .35)):
        ix = np.floor(px[order]).astype(int) + dx   # soft 2x2 dots
        iy = np.floor(py[order]).astype(int) + dy
        ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        ix, iy = ix[ok], iy[ok]
        img[iy, ix] = np.maximum(img[iy, ix], rgb[order][ok]*k)

    def dot(cx, cy, color, power):                  # little 3x3 sparkle
        cx, cy = int(cx), int(cy)
        if 1 <= cx < W-1 and 1 <= cy < H-1:
            for dx, dy, k in ((0,0,1), (1,0,.6), (-1,0,.6), (0,1,.6), (0,-1,.6)):
                img[cy+dy, cx+dx] = np.maximum(img[cy+dy, cx+dx],
                                               np.multiply(color, power*k))

    for n, j in enumerate(range(len(pts) - lights, len(pts), 14)):
        dot(px[j], py[j], to_rgb(SNOW), .5 + .5*sin(2*pi*(6*u - n/8)))
    for sx, sy, p in stars:                         # floating dust
        dot(sx*W, ((sy - u) % 1)*H, to_rgb(GOLD),
            .15 + .45*max(0, sin(2*pi*(3*u + p))))

    base = Image.fromarray((img*255).astype(np.uint8))
    glow = (1.0*blur(base, 2, 1) + 1.1*blur(base, 4, 2)
            + .9*blur(base, 8, 4))
    out = 1 - (1 - img)*exp(-GLOW*1.6*glow)         # glow without harsh clipping
    return (clip(out, 0, 1)*255).astype(np.uint8)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    frames = []
    for i in range(FRAMES):                         # render first, play smoothly
        frames.append(render(i))
        print(f"\rRendering {i+1}/{FRAMES}", end="", flush=True)
    print()

    if SAVE_GIF:
        ims = [Image.fromarray(f) for f in frames]
        ims[0].save("bouquet.gif", save_all=True, append_images=ims[1:],
                    duration=round(1000/FPS), loop=0)

    fig = plt.figure(figsize=(6.4, 8), dpi=100, facecolor="black")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    view = ax.imshow(frames[0])

    def update(i):
        view.set_data(frames[i])
        return (view,)

    anim = FuncAnimation(fig, update, frames=FRAMES,
                         interval=1000/FPS, blit=True)
    plt.show()
