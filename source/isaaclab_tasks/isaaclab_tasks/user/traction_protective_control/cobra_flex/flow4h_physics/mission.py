"""Geometry and public task definition; only the simulator knows the materials."""
import math
import numpy as np
from ..protocol import velocity_command, decode_command, encode_wheels, WHEELS

AXIS = np.array([1., 0., .08]) / math.hypot(1., .08)
NORMAL = np.cross(AXIS, [0., 1., 0.])
TICK = .05
HALF_LENGTH, HALF_WIDTH = .13, .10
SIDE = .32
# Region and material boundaries are not controller inputs.
def layout(scene):
    out = [("approach", -3., .30, -2., 2., "D")]
    limits = [-2., -.14, .14, 2.] if scene in ("S5","S6") else [-2., 0., 2.]
    edges = [.30,.377,.3924,.4078,2.30]
    for j,(x1,x2) in enumerate(zip(edges,edges[1:])):
        for i in reversed(range(len(limits)-1)):
            y1,y2 = limits[i:i+2]
            wet = (scene=="S4" or scene=="S2" and j==0 or scene=="S3" and y1>=0
                   or scene=="S5" and y1<.14 or scene=="S6" and y2>-.14)
            name = ("R","L")[i] if len(limits)==3 else str(i)
            out.append((f"band{j}{name}",x1,x2,y1,y2,"O070" if wet else "D"))
    return out+[("exit",2.30,8.,-2.,2.,"D")]


def extent(psi):
    c,s = np.abs(np.cos(psi)),np.abs(np.sin(psi))
    return HALF_LENGTH*c+HALF_WIDTH*s, HALF_WIDTH*c+HALF_LENGTH*s


def inside(s,y,psi):
    a,b = extent(psi)
    return (s-a > -2.8) & (s+a < 7.8) & (abs(y)+b < 1.8)


def turn_packet(v,yaw,radius):
    decoded = decode_command(velocity_command(v, yaw, radius, .159))
    wire = np.array([decoded[w] for w in WHEELS])
    assert list(decode_command(encode_wheels(decoded)).values()) == wire.tolist()
    return wire


def curve(s, start, end, left, right):
    # Smooth endpoint curvature. Parameters are frozen before dispatch.
    x = min(1.,max(0.,(s-start)/(end-start)))
    d = right-left
    slope = 30*x*x*(1-x)**2*d/(end-start)
    second = 60*x*(1-x)*(1-2*x)*d/(end-start)**2
    return (left+d*x**3*(10+x*(-15+6*x)), math.atan(slope), second/(1+slope*slope)**1.5)


def track(path, pose, speed, yaw, settings):
    s,l,psi = pose
    y,a,b = curve(s,*path)
    v = settings["speed"]
    w = b*v
    desired = w + 1.9*(a-psi) + 4.*(y-l)
    turn = float(np.clip(settings["gain"]*desired-settings["rate_damping"]*yaw,
                         -settings["turn_cap"],settings["turn_cap"]))
    drive = float(np.clip(v+.35*(v-speed), v*.6, v*1.25))
    return y,a,v,w,drive,turn
