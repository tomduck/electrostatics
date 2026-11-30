
# Copyright 2016, 2019 Thomas J. Duck.
# All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, version 3.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

"""electrostatics.py - classes for electrostatics problems"""

from collections.abc import Sequence
from typing import Any, Protocol, TypeAlias

import numpy
import numpy.typing as npt
from numpy import array, arange, linspace, meshgrid, ones_like
from numpy import log10, sin, cos, arctan2, arccos, sqrt, fabs, cumsum
from numpy import radians, pi, inf
from numpy import dot
from numpy import isclose
from numpy import where, insert
from numpy import newaxis
from numpy.linalg import det

from scipy.integrate import RK45
from scipy.interpolate import splrep, splev

import matplotlib
from matplotlib import pyplot
from matplotlib.patches import Circle

# Type aliases.  A point is a 2-vector (shape (2,)); most functions also
# accept N points (shape (N, 2)) and then return one result per point.
Points: TypeAlias = npt.ArrayLike
FloatArray: TypeAlias = npt.NDArray[numpy.floating[Any]]
BoolArray: TypeAlias = npt.NDArray[numpy.bool_]
Values: TypeAlias = float | FloatArray  # A float for one point, else an array

# The area of interest (set by init())
XMIN: float | None = None
XMAX: float | None = None
YMIN: float | None = None
YMAX: float | None = None
ZOOM: float | None = None
XOFFSET: float | None = None


#-----------------------------------------------------------------------------
# Functions

# pylint: disable=too-many-arguments, too-many-positional-arguments
def init(xmin: float, xmax: float, ymin: float, ymax: float,
         zoom: float = 1, xoffset: float = 0) -> None:
    """Initializes the domain."""
    # pylint: disable=global-statement
    global XMIN, XMAX, YMIN, YMAX, ZOOM, XOFFSET
    XMIN, XMAX, YMIN, YMAX, ZOOM, XOFFSET = \
      xmin, xmax, ymin, ymax, zoom, xoffset

def _domain() -> tuple[float, float, float, float, float, float]:
    """Returns (xmin, xmax, ymin, ymax, zoom, xoffset) as set by init()."""
    # pylint: disable=too-many-boolean-expressions
    if XMIN is None or XMAX is None or YMIN is None or YMAX is None \
      or ZOOM is None or XOFFSET is None:
        raise ValueError('Domain must be set using init().')
    return XMIN, XMAX, YMIN, YMAX, ZOOM, XOFFSET

def _window() -> tuple[tuple[float, float], tuple[float, float]]:
    """Returns the x and y limits of the plotted window."""
    xmin, xmax, ymin, ymax, zoom, xoffset = _domain()
    return (xmin/zoom+xoffset, xmax/zoom+xoffset), (ymin/zoom, ymax/zoom)

def _grid(n: int = 200) -> tuple[FloatArray, FloatArray]:
    """Returns x and y coordinate arrays for an n x n grid over the window."""
    xlim, ylim = _window()
    x, y = meshgrid(linspace(*xlim, n), linspace(*ylim, n))
    return x, y

def norm(x: Points) -> Values:
    """Returns the magnitude of the vector x."""
    return sqrt(numpy.sum(array(x)**2, axis=-1))

def point_line_distance(x0: Points, x1: Points, x2: Points) -> Values:
    """Finds the shortest distance between the point x0 and the line x1 to x2.
    Ref: https://mathworld.wolfram.com/Point-LineDistance3-Dimensional.html"""
    x0, x1, x2 = array(x0), array(x1), array(x2)
    assert x1.shape == x2.shape == (2,)
    a, b = x0-x1, x0-x2
    # z-component of the cross product a x b
    return fabs(a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0])/norm(x2-x1)

def angle(x0: Points, x1: Points, x2: Points) -> Values:
    """Returns angle between three points.
    Ref: https://stackoverflow.com/questions/1211212"""
    x0, x1, x2 = array(x0), array(x1), array(x2)
    assert x1.shape == x2.shape == (2,)
    a, b = x1 - x0, x1 - x2
    return arccos(dot(a, b)/(norm(a)*norm(b)))

def is_left(x0: Points, x1: Points, x2: Points) -> bool | BoolArray:
    """Returns True if x0 is left of the line between x1 and x2,
    False otherwise.  Ref: https://stackoverflow.com/questions/1560492"""
    x0, x1, x2 = array(x0), array(x1), array(x2)
    assert x1.shape == x2.shape == (2,)
    matrix = array([x1-x0, x2-x0])
    if len(x0.shape) == 2:
        matrix = matrix.transpose((1, 2, 0))
    return det(matrix) > 0

def lininterp2(x1: npt.ArrayLike, y1: npt.ArrayLike,
               x: npt.ArrayLike) -> FloatArray:
    """Linear interpolation at points x between numpy arrays (x1, y1).
    Only y1 is allowed to be two-dimensional.  The x1 values should be sorted
    from low to high.  Returns a numpy.array of y values corresponding to
    points x.
    """
    y = splev(x, splrep(x1, y1, s=0, k=1))
    return numpy.asarray(y, dtype=numpy.float64)

def finalize_plot() -> None:
    """Finalizes the plot."""
    xlim, ylim = _window()
    ax = pyplot.gca()
    ax.set_xticks([])
    ax.set_yticks([])
    pyplot.xlim(*xlim)
    pyplot.ylim(*ylim)
    pyplot.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)


#-----------------------------------------------------------------------------
# Classes

class Charge(Protocol):
    """What ElectricField and Potential require of a charge."""

    def E(self, x: Points) -> FloatArray:
        """Electric field vector."""
        ...

    def V(self, x: Points) -> Values:
        """Potential."""
        ...

    R: float  # The effective radius of the charge

    def distance(self, x: Points) -> Values:
        """Returns the distance from the point(s) x to the charge."""
        ...

    def is_close(self, x: Points) -> bool:
        """Returns True if the point x is close to the charge."""
        ...

    def plot(self) -> None:
        """Plots the charge."""
        ...


class PointCharge:
    """A point charge."""

    R = 0.01  # The effective radius of the charge

    def __init__(self, q: float, x: Points) -> None:
        """Initializes the quantity of charge 'q' and position vector 'x'."""
        self.q, self.x = q, array(x)

    def E(self, x: Points) -> FloatArray:
        """Electric field vector."""
        if self.q == 0:
            return numpy.zeros(numpy.shape(x))
        dx = x-self.x
        return (self.q*dx.T/numpy.sum(dx**2, axis=-1)**1.5).T

    def V(self, x: Points) -> Values:
        """Potential."""
        return self.q/norm(x-self.x)

    def distance(self, x: Points) -> Values:
        """Returns the distance from the point(s) x to the charge."""
        return norm(x-self.x)

    def is_close(self, x: Points) -> bool:
        """Returns True if x is close to the charge; false otherwise."""
        return bool(self.distance(x) < self.R)

    def plot(self) -> None:
        """Plots the charge."""
        color = 'b' if self.q < 0 else 'r' if self.q > 0 else 'k'
        r = 0.1*(sqrt(fabs(self.q))/2 + 1)
        circle = Circle(tuple(self.x), r, color=color, zorder=10)
        pyplot.gca().add_artist(circle)


class PointChargeFlatland(PointCharge):
    """A point charge in Flatland.
    Ref: https://physics.stackexchange.com/questions/44515"""

    def E(self, x: Points) -> FloatArray:
        """Electric field vector."""
        dx = x-self.x
        return (self.q*dx.T/numpy.sum(dx**2, axis=-1)).T

    def V(self, x: Points) -> Values:
        raise RuntimeError('Not implemented')


class LineCharge:
    """A line charge."""

    R = 0.01  # The effective radius of the charge

    def __init__(self, q: float, x1: Points, x2: Points) -> None:
        """Initializes the quantity of charge 'q' and end point vectors
        'x1' and 'x2'."""
        self.q, self.x1, self.x2 = q, array(x1), array(x2)

    def get_lam(self) -> float:
        """Returns the linear charge density (charge per unit length)."""
        return float(self.q / norm(self.x2 - self.x1))
    lam = property(get_lam)

    def E(self, x: Points) -> FloatArray:
        """Electric field vector.
        Ref: https://web.archive.org/web/20240203203848/
             http://www.phys.uri.edu/gerhard/PHY204/tsl31.pdf
        """
        x = array(x)
        x1, x2, lam = self.x1, self.x2, self.lam

        # Get lengths and angles for the different triangles
        theta1, theta2 = angle(x, x1, x2), pi - angle(x, x2, x1)
        a = point_line_distance(x, x1, x2)
        r1, r2 = norm(x - x1), norm(x - x2)

        # Calculate the parallel and perpendicular components
        sign = where(is_left(x, x1, x2), 1, -1)

        # pylint: disable=invalid-unary-operand-type
        Epara = lam*(1/r2-1/r1)
        Eperp = -sign*lam*(cos(theta2)-cos(theta1))/where(a == 0, inf, a)

        # Transform into the coordinate space and return
        dx = x2 - x1

        if len(x.shape) == 2:
            Epara = Epara[::, newaxis]
            Eperp = Eperp[::, newaxis]

        return Eperp * (array([-dx[1], dx[0]])/norm(dx)) + Epara * (dx/norm(dx))

    def distance(self, x: Points) -> Values:
        """Returns the distance from the point(s) x to the nearest point on
        the line."""
        theta1 = angle(x, self.x1, self.x2)
        theta2 = angle(x, self.x2, self.x1)
        beside = (theta1 < radians(90)) & (theta2 < radians(90))
        return where(beside, point_line_distance(x, self.x1, self.x2),
                     numpy.minimum(norm(self.x1-x), norm(self.x2-x)))

    def is_close(self, x: Points) -> bool:
        """Returns True if x is close to the charge."""
        return bool(self.distance(x) < self.R)

    def V(self, x: Points) -> Values:
        """Potential.
        Ref: https://doi.org/10.1119/1.2348889
        """
        r1 = norm(x-self.x1)
        r2 = norm(x-self.x2)
        L = norm(self.x2-self.x1)
        return self.lam*numpy.log((r1+r2+L)/(r1+r2-L))

    def plot(self) -> None:
        """Plots the charge."""
        color = 'b' if self.q < 0 else 'r' if self.q > 0 else 'k'
        x, y = zip(self.x1, self.x2)
        width = 5*(sqrt(fabs(self.lam))/2 + 1)
        pyplot.plot(x, y, color, linewidth=width)


# pylint: disable=too-few-public-methods
class FieldLine:
    """A Field Line."""

    def __init__(self, x: Sequence[Points]) -> None:
        """Initializes the field line points 'x'."""
        self.x = x

    def plot(self, linewidth: float | None = None, linestyle: str = '-',
             startarrows: bool = True, endarrows: bool = True) -> None:
        """Plots the field line and arrows."""

        if linewidth is None:
            linewidth = float(matplotlib.rcParams['lines.linewidth'])

        x, y = zip(*self.x)
        pyplot.plot(x, y, color='k', linewidth=linewidth, linestyle=linestyle)

        n = int(len(x)/2) if len(x) < 225 else 75
        if startarrows:
            pyplot.arrow(x[n], y[n], (x[n+1]-x[n])/100., (y[n+1]-y[n])/100.,
                         fc="k", ec="k",
                         head_width=0.1*linewidth, head_length=0.1*linewidth)

        if len(x) < 225 or not endarrows:
            return

        pyplot.arrow(x[-n], y[-n],
                     (x[-n+1]-x[-n])/100., (y[-n+1]-y[-n])/100.,
                     fc="k", ec="k",
                     head_width=0.1*linewidth, head_length=0.1*linewidth)


class ElectricField:
    """The electric field owing to a collection of charges."""

    # The spacing of the points along a field line.  It must be less than
    # the diameter 2R of the charges, so that a line that reaches a charge
    # always has a point within R of it, however large the solver's steps.
    dt = 0.008

    def __init__(self, charges: Sequence[Charge]) -> None:
        """Initializes the field given 'charges'."""
        self.charges = charges

    def vector(self, x: Points) -> FloatArray:
        """Returns the field vector."""
        return numpy.sum([charge.E(x) for charge in self.charges], axis=0)

    def magnitude(self, x: Points) -> Values:
        """Returns the magnitude of the field vector."""
        return norm(self.vector(x))

    def angle(self, x: Points) -> Values:
        """Returns the field vector's angle from the x-axis (in radians)."""
        return arctan2(*(self.vector(x).T[::-1])) # arctan2 gets quadrant right

    def direction(self, x: Points) -> FloatArray:
        """Returns a unit vector pointing in the direction of the field."""
        v = self.vector(x)
        return (v.T/norm(v)).T

    def projection(self, x: Points, a: Values) -> Values:
        """Returns the projection of the field vector on a line at given angle
        from x-axis."""
        return self.magnitude(x) * cos(a - self.angle(x))

    def line(self, x0: Points) -> FieldLine:
        """Returns the field line passing through x0.
        Refs: http://folk.uib.no/fcihh/seminar/lec1.pdf and lect2.pdf (archived
              at https://web.archive.org/)
              https://www.numbercrunch.de/blog/2013/05/visualizing-streamlines/
        and especially: "Electric field line diagrams don't work",
        https://doi.org/10.1119/1.18237
        """

        x0 = array(x0, dtype=float)

        # Trace the line forward and backward from x0, then join the halves
        # (dropping the duplicated starting point)
        forward, backward = self._half_line(x0, 1), self._half_line(x0, -1)
        return FieldLine(list(backward[:0:-1]) + list(forward))

    def _half_line(self, x0: FloatArray, sign: int) -> FloatArray:
        """Traces the field line from x0, forward (sign=1) or backward
        (sign=-1).  The field direction is a unit vector, so t is the
        distance along the line.  Points are output every dt; the line ends
        with the first point that is at a charge or outside the domain."""

        xmin, xmax, ymin, ymax, _, _ = _domain()
        tmax = 10*((xmax-xmin) + (ymax-ymin))  # A bound on the line length

        def streamline(_t: float, y: FloatArray) -> FloatArray:
            return self.direction(y)

        solver = RK45(streamline, 0, x0, sign*tmax, rtol=1e-6, atol=1e-9)
        points, k = [x0[newaxis]], 1  # k is the index of the next point
        while solver.status == 'running':
            solver.step()
            n = int(abs(solver.t)/self.dt)  # Last point index in this step
            if n < k:
                continue
            y = solver.dense_output()(sign*self.dt*arange(k, n+1)).T
            flags = self._stops(y)
            if flags.any():
                points.append(y[:numpy.argmax(flags)+1])
                break
            points.append(y)
            k = n + 1
        return numpy.concatenate(points)

    def _stops(self, y: FloatArray) -> BoolArray:
        """Flags the points y (shape (N, 2)) that are at a charge or outside
        the domain, where field lines end."""
        xmin, xmax, ymin, ymax, _, _ = _domain()
        flags = (y[:, 0] <= xmin) | (y[:, 0] >= xmax) | \
                (y[:, 1] <= ymin) | (y[:, 1] >= ymax)
        for c in self.charges:
            flags |= numpy.asarray(c.distance(y)) < c.R
        return flags

    def plot(self, nmin: float = -3.5, nmax: float = 1.5) -> None:
        """Plots the field magnitude."""
        x, y = _grid()
        points = numpy.stack([x.ravel(), y.ravel()], axis=-1)
        z = log10(numpy.asarray(self.magnitude(points))).reshape(x.shape)
        levels = arange(nmin, nmax+0.2, 0.2)
        cmap = matplotlib.colormaps['plasma']
        pyplot.contourf(x, y, numpy.clip(z, nmin, nmax),
                        10, cmap=cmap, levels=levels, extend='both')


class Potential:
    """The potential owing to a collection of charges."""

    def __init__(self, charges: Sequence[Charge]) -> None:
        """Initializes the potential given 'charges'."""
        self.charges = charges

    def magnitude(self, x: Points) -> Values:
        """Returns the magnitude of the potential."""
        return sum(charge.V(x) for charge in self.charges)

    # pylint: disable=too-many-arguments, too-many-positional-arguments
    def plot(self, zmin: float = -1.5, zmax: float = 1.5, step: float = 0.25,
             linewidth: float | None = 1, linestyle: str = ':') -> None:
        """Plots the equipotential contours."""

        if linewidth is None:
            linewidth = matplotlib.rcParams['lines.linewidth']

        x, y = _grid()
        points = numpy.stack([x.ravel(), y.ravel()], axis=-1)
        z = numpy.asarray(self.magnitude(points)).reshape(x.shape)
        # levels = arange(nmin, nmax+0.2, 0.2)
        # cmap = matplotlib.colormaps['plasma']
        pyplot.contour(x, y, z, numpy.arange(zmin, zmax+step, step),
                       linewidths=linewidth, linestyles=linestyle, colors='k')


# pylint: disable=too-few-public-methods
class GaussianCircle:
    """A Gaussian circle with radius r."""

    def __init__(self, x: Points, r: float, a0: float = 0) -> None:
        """Initializes the Gaussian surface at position vector 'x'
        and given radius 'r'.  'a0' defines an offset angle (in radians) CCW
        from the x-axis.  Use this to identify the axis around which flux
        points should be symmetric."""
        self.x = array(x)
        self.r = r
        self.a0 = a0

    def fluxpoints(self, field: ElectricField, n: int,
                   uniform: bool = False) -> FloatArray:
        """Returns points where field lines should enter/exit the surface.

        The flux points are usually chosen so that they are equally separated
        in electric field flux.  However, if 'uniform' is True then the points
        are equispaced.

        This method requires that the flux be in xor out everywhere on the
        circle (unless 'uniform' is True)."""

        # Create a dense array of points around the circle
        a = radians(linspace(0, 360, 1001)) + self.a0
        assert len(a)%4 == 1
        x = self.r*array([cos(a), sin(a)]).T + self.x

        if uniform:
            flux = ones_like(a)

        else:
            # Get the flux through each point.  Ensure the fluxes are either
            # all in or all out.
            flux = numpy.asarray(field.projection(x, a))

            if numpy.sum(flux) < 0:
                flux *= -1
            assert numpy.all(flux > 0)

        # Create an integrated flux curve
        intflux = insert(cumsum((flux[:-1]+flux[1:])/2), 0, 0)
        assert isclose(intflux[-1], numpy.sum(flux[:-1]))

        # Divide the integrated flux curve into n+1 portions, and calculate
        # the corresponding angles.
        v = linspace(0, intflux[-1], n+1)
        a = lininterp2(intflux, a, v)[:-1]

        return self.r*array([cos(a), sin(a)]).T + self.x
