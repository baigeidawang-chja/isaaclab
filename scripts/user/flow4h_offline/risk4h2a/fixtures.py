"""Independent synthetic streams. These helpers never change 4H-0 inputs."""
from dataclasses import replace
import replay

from flow4h.risk_marking.events import Estimate, Journal, Location, Result, Route, Start
from flow4h.risk_marking.geometry import Bounds
from .drive import drive

CAR = replay.CAR
ROAD = Route("ramp", "slope_local", "v1", "up", "straight_test")
ERR = Bounds(.003, .020, .001, 0., "synthetic_fixture")


def start(book, scope=CAR, route=ROAD, t=0.):
    book.push(Start(scope, "begin", t, t, route), t)


def loc(k, s, scope=CAR, route=ROAD, **options):
    return replace(Location(scope, f"nav{k}", k/20, k/20, route, s, bounds=ERR), **options)


def est(k, rho=.5, scope=CAR, route=ROAD, anomaly=1., recovered=0., conf=.9, peak=None, **options):
    values = (anomaly, recovered, rho, .1, 1-rho-.1, conf,
              max(.5, rho) if peak is None else peak, .05)
    return replace(Estimate(scope, f"est{k}", k/20, k/20, route, values), **options)


def result(k, scope=CAR, kind="passed", source="synthetic_upper"):
    return Result(scope, f"result{k}", k/20, k/20, kind, source)


def section(book, index=0):
    return book.view()["attempts"][index]["sections"][-1]


def collect(case, *, scope=CAR, book=None, route=ROAD, locate=True, confirm=True,
            writer=None, end=186):
    """The scenario name stays in the fixture. Only typed messages reach the journal."""
    if book is None:
        book = Journal()

    def receive(view):
        k, t = view.tick, view.at
        if k == 0:
            start(book, scope, route)
        book.push(view, t)
        if case in ("short", "normal"):
            book.push(loc(k, 1.477 + .0077*k, scope, route, valid=locate), t)
            anomaly = case == "short" and k < 3
            recovery = case == "short" and k >= 3
            book.push(est(k, .5 + k*.05, scope, route, float(anomaly), float(recovery)), t)
            if k == 5 and confirm:
                book.push(result(k, scope), t)
        elif 79 <= k <= 183:
            # Synthetic front samples; positions are never derived from simulated commands.
            s = 1.477 + .0077 * (min(k, 100)-79)
            if case in ("expiry", "close"):
                s -= .005 * max(0, k-180)
            book.push(loc(k, s, scope, route, valid=locate), t)
            if k <= 100:
                book.push(est(k, .5 + .05*(k-79), scope, route), t)
            if k == 181 and case in ("expiry", "close"):
                book.push(est(k, .02, scope, route), t)  # must not move the old estimate

    trace = drive(case, sink=receive, writer=writer, scope=scope, end=end)
    return book, trace
