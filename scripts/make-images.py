#!/usr/bin/env python3

# Copyright 2026 Thomas J. Duck.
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

"""Regenerates the images in images/ by running the examples.

Usage: scripts/make-images.py [-o OUTDIR] [-j JOBS] [EXAMPLE ...]

Each example is run in its own process with a non-interactive backend, and
pyplot.show() is replaced by a function that saves every open figure.  The
examples themselves are left unchanged.  EXAMPLE names are given without
the .py extension (e.g. "dipole"); by default all examples are rendered.
The electrostatics.py in this repository is used, not an installed copy.
"""

import argparse
import concurrent.futures
import os
import pathlib
import runpy
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / 'examples'
IMAGES = ROOT / 'images'

DPI = 200  # Gives 1200x900 images for the examples' 6x4.5 inch figures

# Image names for examples that make more than one figure, in figure order.
# Any other example makes one figure, named after the example.
FIGURES = {
    'dipole': ['dipole', 'dipole-vectors'],
}


def render(example: str, outdir: pathlib.Path) -> None:
    """Runs the example and saves its figures.  Called in a child process."""

    # pylint: disable=import-outside-toplevel
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot

    names = FIGURES.get(example, [example])

    def show() -> None:
        nums = pyplot.get_fignums()
        if len(nums) != len(names):
            raise RuntimeError(f'{example}: made {len(nums)} figure(s); '
                               f'expected {len(names)} ({", ".join(names)})')
        for num, name in zip(nums, names):
            # No Software key, so reruns give identical files
            pyplot.figure(num).savefig(outdir / f'{name}.png', dpi=DPI,
                                       metadata={'Software': None})
        pyplot.close('all')

    pyplot.show = show
    sys.path.insert(0, str(ROOT))
    sys.argv = [str(EXAMPLES / f'{example}.py')]
    runpy.run_path(sys.argv[0], run_name='__main__')


def run(example: str, outdir: pathlib.Path) -> tuple[bool, float, str]:
    """Renders one example in a child process; returns (ok, seconds, log)."""
    start = time.monotonic()
    proc = subprocess.run(
        [sys.executable, __file__, '--child', '-o', str(outdir), example],
        capture_output=True, text=True, check=False)
    return proc.returncode == 0, time.monotonic() - start, proc.stderr


def main() -> None:
    """Parses arguments and renders the examples in parallel."""
    parser = argparse.ArgumentParser(
        description='Regenerates images/ from examples/.')
    parser.add_argument('examples', nargs='*', metavar='EXAMPLE',
                        help='example names without .py (default: all)')
    parser.add_argument('-o', '--outdir', type=pathlib.Path, default=IMAGES,
                        help='output directory (default: images/)')
    parser.add_argument('-j', '--jobs', type=int, default=os.cpu_count(),
                        help='number of examples to run at once')
    parser.add_argument('--child', action='store_true',
                        help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.child:
        render(args.examples[0], args.outdir)
        return

    available = sorted(p.stem for p in EXAMPLES.glob('*.py'))
    examples = args.examples or available
    unknown = set(examples) - set(available)
    if unknown:
        parser.error('unknown example(s): ' + ', '.join(sorted(unknown)))

    args.outdir.mkdir(parents=True, exist_ok=True)

    failed = []
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        futures = {pool.submit(run, ex, args.outdir): ex for ex in examples}
        for future in concurrent.futures.as_completed(futures):
            example = futures[future]
            ok, seconds, log = future.result()
            print(f'{"ok  " if ok else "FAIL"} {seconds:5.1f}s  {example}',
                  flush=True)
            if not ok:
                failed.append(example)
                print(log, file=sys.stderr)

    if failed:
        sys.exit(f'{len(failed)} example(s) failed: ' + ', '.join(failed))


if __name__ == '__main__':
    main()
