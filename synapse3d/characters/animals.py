"""Cartoon animals."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..core.errors import InvalidParameterError
from ..geometry.builders import Sweep, circle
from ..geometry.primitives import Capsule, Cone, Cylinder, RoundedBox
from .base import BLACK, WHITE, Character, Face, blob, fur, part, turn


class _Look(NamedTuple):
    coat: str
    belly: str
    paws: str
    inner: str
    size: float
    ears: str
    brow: str


KINDS: dict[str, _Look] = {
    "mouse": _Look("#a7afc0", "#f3e9dc", "#a7afc0", "#f2a0a8", 1.0, "round", "#5d6273"),
    "rabbit": _Look("#f4efe8", "#ffffff", "#f4efe8", "#f2a0a8", 1.32, "long", "#8a7f78"),
    "fox": _Look("#e8722c", "#fff3e2", "#4a2a1c", "#4a2a1c", 1.42, "pointed", "#5a2a14"),
    "cat": _Look("#8d8f98", "#f5f2ec", "#f5f2ec", "#f2a0a8", 1.35, "pointed", "#4c4e57"),
    "bear": _Look("#9a6a43", "#e2c39c", "#7c5233", "#e2c39c", 1.8, "small", "#5a3a22"),
    "panda": _Look("#f6f6f4", "#ffffff", "#2b2b30", "#2b2b30", 1.75, "small", "#2b2b30"),
}


class Animal(Character):
    """Small animal standing on two feet: ``mouse``, ``rabbit``, ``fox``, ``cat``, ``bear`` or ``panda``.

    ``Animal("fox", color="#ffffff")`` recolours the coat. The rabbit hops; the others walk.
    """

    def __init__(self, kind: str = "mouse", name: str | None = None, size: float = 1.0, color: str | None = None) -> None:
        if kind not in KINDS:
            raise InvalidParameterError(f"Unknown animal '{kind}'.", suggestion=f"Use one of {list(KINDS)}, Elephant or Duck.")
        look = KINDS[kind]
        super().__init__(name, size * look.size)
        if name is None:
            self._name = kind
        self.species, self.hops = kind, kind == "rabbit"
        self.step_length = 0.75 if self.hops else 0.7
        coat = color or look.coat
        body = self.body
        body.add(blob((.205, .25, .185), coat, (0, .29, 0)), blob((.15, .19, .10), look.belly, (0, .27, .105)))
        self.feet = [part("foot", (.10 * s, .0505, .05), blob((.075, .05, .12), look.paws if color is None else coat)) for s in (-1, 1)]
        self.add(*self.feet)
        sleeves = coat if kind != "panda" else look.paws
        self.arms = [part("arm", (.165 * s, .43, .04), Capsule(.048, .24, fur(sleeves)).translate(y=-.09),
                          blob(.052, look.belly if kind in ("mouse", "rabbit") else look.paws, (0, -.20, 0), 20)) for s in (-1, 1)]
        body.add(*self.arms)
        self.arms[0].add_socket("hand", (0, -.21, .03))
        self.head = h = part("head", (0, .50, .02))
        body.add(h)
        self.eye_height = .72
        h.add(blob((.265, .245, .235), coat, (0, .19, 0)))
        self.ears = []
        nose = blob((.030, .024, .022), BLACK if kind != "mouse" and kind != "rabbit" else look.inner, (0, .148, .268), 20)
        mouth = (0.0, .088, .268)
        if look.ears == "round":
            h.add(blob((.105, .075, .09), look.belly, (0, .115, .195)))
            nose.position, mouth = (0, .145, .285), (0, .085, .278)
            self.ears = [part("ear", (.19 * s, .36, -.02), blob((.155, .155, .035), coat, (.05 * s, .09, 0)),
                              blob((.11, .11, .03), look.inner, (.05 * s, .09, .015))) for s in (-1, 1)]
            body.add(Sweep(circle(.018, 10), [(0, .12, -.15), (.05, .07, -.32), (.18, .10, -.45), (.24, .22, -.5)], fur(look.inner)))
        elif look.ears == "long":
            h.add(blob((.10, .07, .08), look.belly, (0, .115, .19)))
            self.ears = [part("ear", (.10 * s, .38, -.02), blob((.068, .23, .045), coat, (0, .20, 0)),
                              blob((.04, .17, .03), look.inner, (0, .20, .025))) for s in (-1, 1)]
            body.add(blob(.08, look.belly, (0, .16, -.19)))
            for s in (-1, 1):
                h.add(RoundedBox((.026, .036, .012), .004, WHITE).place_at((.014 * s, .062, .262)))
            mouth = (0, .092, .262)
        elif look.ears == "small":
            h.add(blob((.115, .08, .095), look.belly, (0, .115, .185)))
            nose.position, mouth = (0, .15, .283), (0, .085, .282)
            self.ears = [part("ear", (.185 * s, .35, -.01), blob((.085, .085, .04), coat if kind != "panda" else look.paws, (0, .04, 0)),
                              blob((.05, .05, .03), look.inner, (0, .04, .022))) for s in (-1, 1)]
            body.add(blob(.06, coat, (0, .17, -.185)))
            if kind == "panda":
                for s in (-1, 1):
                    patch = blob((.075, .09, .04), look.paws, (.108 * s, .205, .193), 24)
                    turn(patch, y=26 * s, z=-22 * s)
                    h.add(patch)
        else:
            if kind == "fox":
                h.add(blob((.20, .115, .16), look.belly, (0, .095, .10)), blob((.075, .06, .15), look.belly, (0, .11, .23)))
                nose.position, nose.scale, mouth = (0, .145, .375), (.034, .028, .028), (0, .062, .30)
            else:
                h.add(blob((.095, .065, .08), look.belly, (0, .11, .195)))
                whisker = fur("#ffffff")
                for s in (-1, 1):
                    for i in (-1, 0, 1):
                        h.add(Capsule(.003, .17, whisker, segments=8).rotate(z=90 + 10 * i * s).place_at((.17 * s, .115 + .025 * i, .225)))
            self.ears = []
            for s in (-1, 1):
                ear = part("ear", (.155 * s, .35, -.01), Cone(.095, .23, fur(coat), segments=32).translate(y=.09),
                           Cone(.055, .16, fur(look.inner), segments=24).place_at((0, .075, .045)))
                ear.scale = (1, 1, .7)
                self.ears.append(ear)
            if kind == "fox":
                self.tail = part("tail", (0, .16, -.15), blob((.10, .11, .24), coat, (0, .06, -.2)), blob((.075, .085, .11), look.belly, (0, .10, -.40)))
                turn(self.tail, x=30, y=35)
            else:
                self.tail = part("tail", (0, .14, -.16), Sweep(circle(.03, 12), [(0, 0, 0), (0, .02, -.16), (0, .14, -.27), (.02, .3, -.29), (.05, .4, -.22)], fur(coat)))
            body.add(self.tail)
        h.add(nose, *self.ears)
        for s in (-1, 1):
            h.add(blob((.045, .028, .02), "#f7a8a0", (.175 * s, .115, .165), 20))
        self.face = Face(h, (.105, .215, .213), .046, mouth, .045, look.brow)
        self._start()

    def _pose(self, t: float) -> None:
        up, crouch, go = self._motion()
        phase = self._phase()
        bounce = abs(np.sin(phase if self.hops else phase)) * (.26 if self.hops else .045) * go + up
        breath = .012 * np.sin(2.4 * t + self.size_factor * 5)
        squash = breath + crouch + (.10 * go * (.5 - abs(np.sin(phase))) if self.hops else 0)
        self.body.position = (0, bounce, 0)
        self.body.scale = (1 + squash * .5, 1 - squash, 1 + squash * .5)
        turn(self.body, x=10 * go, z=0 if self.hops else 5 * go * np.sin(phase))
        for i, foot in enumerate(self.feet):
            swing = phase + (0 if self.hops else np.pi * i)
            x = foot.position[0]
            foot.position = (x, .0505 + up + (abs(np.sin(phase)) * .26 * go if self.hops else .06 * max(0, np.sin(swing)) * go),
                             .05 + (.03 if self.hops else .10) * np.cos(swing) * go)
        wave = float(self._get("wave"))
        mood = float(self._get("mood")[0])
        for i, arm in enumerate(self.arms):
            s = -1 if i == 0 else 1
            lift = wave if i == 1 else 0.0
            turn(arm, x=-28 * go * np.sin(phase + np.pi * i) * (1 - lift), z=s * (8 + (140 + 16 * np.sin(13 * t)) * lift))
        yaw, pitch = self._gaze()
        turn(self.head, x=-pitch + 2 * np.sin(1.7 * t + self.size_factor), y=yaw)
        droop = max(0.0, -mood)
        for i, ear in enumerate(self.ears):
            s = -1 if i == 0 else 1
            if self.hops:
                turn(ear, x=-14 * go * np.sin(phase) + 18 * droop, z=-s * (8 + 100 * droop + 3 * np.sin(2.1 * t + i)))
            else:
                turn(ear, z=-s * (38 * droop + 3 * np.sin(2.6 * t + i)))
        if hasattr(self, "tail") and self.species == "cat":
            turn(self.tail, z=16 * np.sin(1.9 * t), y=14 * np.sin(1.3 * t))
        self._express(self.face, t)


class Elephant(Character):
    """Big four-legged elephant with a trunk that curls. About 4.7 m tall at size 1."""

    step_length = 3.3
    pace = 1.6

    def __init__(self, name: str | None = None, size: float = 1.0, color: str = "#8fa3bd") -> None:
        super().__init__(name, size)
        c, dark, pink = color, "#7c90ab", "#eab0b8"
        body = self.body
        body.add(blob((1.38, 1.18, 2.25), c, (0, 2.95, 0), 64), blob((1.0, .5, 1.6), "#a5b6cc", (0, 2.30, 0)))
        self.legs = []
        for z in (1.45, -1.45):
            for s in (-1, 1):
                leg = part("leg", (.93 * s, 2.35, z), Cylinder(.43, 2.0, fur(c), segments=40).translate(y=-1.15), blob((.47, .55, .5), c, (0, -.15, 0)),
                           Cylinder(.47, .3, fur(dark), segments=40).translate(y=-2.2))
                for a in np.radians((-35, 0, 35)):
                    leg.add(blob((.10, .09, .05), "#f2ece2", (.45 * np.sin(a), -2.24, .45 * np.cos(a)), 16))
                self.legs.append(leg)
        self.add(*self.legs)
        self.head = h = part("head", (0, 3.45, 1.85))
        body.add(h)
        self.eye_height = 3.85
        h.add(blob((1.02, 1.0, .95), c, (0, .30, .55), 56), blob((.62, .5, .5), c, (0, -.18, 1.0)))
        self.ears = [part("ear", (.80 * s, .45, .30), blob((.95, 1.12, .10), c, (.72 * s, -.10, 0)), blob((.74, .88, .07), pink, (.74 * s, -.10, .055)))
                     for s in (-1, 1)]
        h.add(*self.ears, *(blob((.17, .10, .06), "#f0a7ac", (.62 * s, .05, 1.24), 20) for s in (-1, 1)))
        for x in (-.12, 0, .12):
            h.add(Sweep(circle(.025, 8), [(x, 1.25, .5), (x * 1.6, 1.45, .48), (x * 2.6, 1.56, .55)], fur("#5d6c84")))
        self.face = Face(h, (.47, .40, 1.34), .17, None, 0, "#5d6c84")
        self.trunk = [blob(.30 * (1 - i / 25) ** .8 + .125, c if i % 3 else "#8699b4", segments=28) for i in range(26)]
        h.add(*self.trunk)
        self.tail = part("tail", (0, 3.2, -2.2), Sweep(circle(.05, 10), [(0, 0, 0), (0, -.4, -.2), (0, -1.0, -.18)], fur(c)),
                         blob((.10, .2, .10), "#5d6c84", (0, -1.1, -.18)))
        body.add(self.tail)
        self._start()

    def _pose(self, t: float) -> None:
        up, crouch, go = self._motion()
        phase = self._phase()
        self.body.position = (0, .05 * abs(np.sin(phase)) * go - crouch + up + .015 * np.sin(1.5 * t), 0)
        turn(self.body, z=1.6 * np.sin(phase) * go)
        for leg, shift in zip(self.legs, (0, np.pi, np.pi, 0), strict=True):
            turn(leg, x=20 * np.sin(phase + shift) * go)
            leg.position = (leg.position[0], 2.35 + up + .16 * max(0, -np.cos(phase + shift)) * go, leg.position[2])
        yaw, pitch = self._gaze()
        turn(self.head, x=-pitch + 1.2 * np.sin(1.2 * t), y=yaw)
        for s, ear in zip((-1, 1), self.ears, strict=True):
            turn(ear, y=s * (20 + 5 * np.sin(1.9 * t)))
        wave = float(self._get("wave"))
        p, angle = np.array([0, -.05, 1.35]), np.radians(-70 + 95 * wave)
        curl = np.radians(2.0 + (4.2 + 1.5 * np.sin(7 * t)) * wave)
        side = np.radians(5 * np.sin(.9 * t) + 22 * wave * np.sin(6 * t))
        for i, piece in enumerate(self.trunk):
            piece.position = p
            w = side * i / 25
            p = p + .105 * np.array([np.sin(w), np.sin(angle), np.cos(angle) * np.cos(w)])
            angle += curl
        turn(self.tail, z=14 * np.sin(2.3 * t))
        self._express(self.face, t)


class Duck(Character):
    """Little duck that waddles and flaps."""

    step_length = 0.45

    def __init__(self, name: str | None = None, size: float = 1.0, color: str = "#ffd23c") -> None:
        super().__init__(name, size)
        y, o = color, "#f58a1f"
        body = self.body
        body.add(blob((.24, .20, .32), y, (0, .33, 0)), blob((.10, .10, .14), y, (0, .44, -.30)))
        self.wings = [part("wing", (.21 * s, .38, .04), blob((.05, .11, .19), "#f5bd22" if color == "#ffd23c" else y, (.02 * s, -.02, -.05))) for s in (-1, 1)]
        self.head = part("head", (0, .55, .20), blob(.185, y, (0, .13, 0)), blob((.10, .035, .11), o, (0, .10, .20)),
                         blob((.085, .022, .085), "#d9701a", (0, .075, .18)), blob((.03, .06, .03), y, (0, .33, -.02)))
        body.add(*self.wings, self.head)
        self.eye_height = .72
        self.face = Face(self.head, (.085, .175, .145), .033, None, 0, "#c98a10")
        self.feet = [part("foot", (.09 * s, .0255, .03), blob((.08, .025, .12), o), Cylinder(.02, .16, fur(o)).translate(y=.09)) for s in (-1, 1)]
        self.add(*self.feet)
        self._start()

    def _pose(self, t: float) -> None:
        up, crouch, go = self._motion()
        phase = self._phase()
        self.body.position = (0, up - .2 * crouch, 0)
        turn(self.body, z=9 * np.sin(phase) * go)
        yaw, pitch = self._gaze()
        self.head.position = (0, .55, .20 + .04 * np.sin(2 * phase) * go)
        turn(self.head, x=-pitch, y=yaw)
        for i, foot in enumerate(self.feet):
            foot.position = (foot.position[0], .0255 + up + .06 * max(0, np.sin(phase + np.pi * i)) * go, .03 + .09 * np.cos(phase + np.pi * i) * go)
        flap = max(float(self._get("wave")), min(1.0, up * 6))
        for s, wing in zip((-1, 1), self.wings, strict=True):
            turn(wing, z=s * (8 + flap * (45 + 40 * np.sin(26 * t))))
        self._express(self.face, t)
