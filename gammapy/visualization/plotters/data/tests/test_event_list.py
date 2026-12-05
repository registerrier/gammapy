# Licensed under a 3-clause BSD style license - see LICENSE.rst
import pytest
import numpy as np
from numpy.testing import assert_allclose
import astropy.units as u
from astropy.table import Table
from astropy.time import Time
from astropy.visualization.wcsaxes import WCSAxes
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.collections import QuadMesh
from matplotlib.colors import LogNorm
from matplotlib.container import ErrorbarContainer
from matplotlib.testing.decorators import check_figures_equal
from gammapy.data import EventList
from gammapy.utils.testing import mpl_plot_check, requires_data
from gammapy.visualization.plotters.data import EventListPlotter

N_EVENTS = 1000

HIST_METHODS = [
    "plot_energy",
    "plot_time",
    "plot_offset2_distribution",
    "plot_energy_offset",
]


def make_event_table():
    rng = np.random.default_rng(42)
    table = Table()
    table["RA"] = rng.normal(83.63, 0.5, N_EVENTS) * u.deg
    table["DEC"] = rng.normal(22.01, 0.5, N_EVENTS) * u.deg
    table["ENERGY"] = 10 ** rng.uniform(-1, 2, N_EVENTS) * u.TeV
    table["TIME"] = Time("2025-01-01") + rng.uniform(0, 1800, N_EVENTS) * u.s
    return table


@pytest.fixture(scope="module")
def pointed_events():
    table = make_event_table()
    table.meta["RA_PNT"] = 83.63
    table.meta["DEC_PNT"] = 22.51
    return EventList(table)


@pytest.fixture(scope="module")
def survey_events():
    return EventList(make_event_table())


def test_plot_energy(pointed_events):
    plotter = EventListPlotter()
    with mpl_plot_check():
        ax = plotter.plot_energy(pointed_events, color="red")

    assert len(ax.patches) == 1
    assert_allclose(ax.patches[0].get_edgecolor(), (1, 0, 0, 1))
    assert ax.get_xscale() == "log"
    assert ax.get_yscale() == "log"
    assert ax.get_ylabel() == "Counts"


def test_plot_time(pointed_events):
    plotter = EventListPlotter()
    with mpl_plot_check():
        ax = plotter.plot_time(pointed_events)

    assert len(ax.containers) == 1
    assert isinstance(ax.containers[0], ErrorbarContainer)
    assert ax.get_xlabel().startswith("Time [")
    assert ax.get_ylabel() == "Counts"


def test_plot_offset2_distribution(pointed_events):
    plotter = EventListPlotter()
    with mpl_plot_check():
        ax = plotter.plot_offset2_distribution(pointed_events)

    assert len(ax.patches) == 1
    assert ax.get_xlabel().startswith(r"Offset$^2$")
    assert ax.get_ylabel() == "Counts"


def test_plot_offset2_distribution_custom(pointed_events):
    plotter = EventListPlotter()
    center = pointed_events.radec[0]
    bins = np.linspace(0, 0.3**2, 10) * u.deg**2
    with mpl_plot_check():
        ax = plotter.plot_offset2_distribution(pointed_events, center=center, bins=bins)

    assert len(ax.patches) == 1


def test_plot_energy_offset(pointed_events):
    plotter = EventListPlotter()
    with mpl_plot_check():
        ax = plotter.plot_energy_offset(pointed_events)

    assert len(ax.collections) == 1
    mesh = ax.collections[0]
    assert isinstance(mesh, QuadMesh)
    assert isinstance(mesh.norm, LogNorm)
    assert mesh.get_array().shape == (30, 50)
    # The last energy edge from `MapAxis.from_energy_bounds` can round just
    # below the maximum event energy, dropping that event (same as EventList).
    assert N_EVENTS - 1 <= mesh.get_array().sum() <= N_EVENTS


@pytest.mark.parametrize("allsky", [False, True])
def test_plot_image(pointed_events, allsky):
    plotter = EventListPlotter()
    with mpl_plot_check():
        ax = plotter.plot_image(pointed_events, allsky=allsky)

    assert isinstance(ax, WCSAxes)
    assert len(ax.images) == 1


def test_plot_center_fallback(pointed_events, survey_events):
    center = EventListPlotter._center(pointed_events)
    assert center.separation(pointed_events.pointing_radec) == 0 * u.deg

    center = EventListPlotter._center(survey_events)
    assert center.separation(survey_events.galactic_median) == 0 * u.deg


@pytest.mark.parametrize(("allsky", "n_axes"), [(False, 5), (True, 3)])
def test_peek(pointed_events, allsky, n_axes):
    plotter = EventListPlotter()
    with mpl_plot_check():
        plotter.peek(pointed_events, allsky=allsky)
        fig = plt.gcf()

    assert len(fig.axes) == n_axes


def test_peek_figsize(pointed_events):
    plotter = EventListPlotter()
    with mpl_plot_check():
        plotter.peek(pointed_events, figsize=(6, 4))
        fig = plt.gcf()

    assert_allclose(fig.get_size_inches(), (6, 4))


def test_peek_survey(survey_events):
    plotter = EventListPlotter()
    with mpl_plot_check():
        plotter.peek(survey_events)


@pytest.mark.parametrize("method", HIST_METHODS)
def test_rc_params_applied(pointed_events, method):
    default_size = matplotlib.rcParams["axes.labelsize"]
    plotter = EventListPlotter(rc_params={"axes.labelsize": 20})

    with mpl_plot_check():
        ax = getattr(plotter, method)(pointed_events)

    assert ax.yaxis.label.get_fontsize() == 20
    assert matplotlib.rcParams["axes.labelsize"] == default_size


@pytest.mark.parametrize("method", HIST_METHODS)
@check_figures_equal(extensions=["png"])
def test_matches_eventlist(pointed_events, method, fig_test, fig_ref):
    getattr(EventListPlotter(), method)(pointed_events, ax=fig_test.add_subplot())
    getattr(pointed_events, method)(ax=fig_ref.add_subplot())


@check_figures_equal(extensions=["png"])
def test_plot_image_matches_eventlist(pointed_events, fig_test, fig_ref):
    plotter = EventListPlotter()
    geom = plotter._counts_geom(pointed_events)

    plotter.plot_image(pointed_events, ax=fig_test.add_subplot(projection=geom.wcs))
    pointed_events.plot_image(ax=fig_ref.add_subplot(projection=geom.wcs))


@requires_data()
def test_peek_hess():
    events = EventList.read(
        "$GAMMAPY_DATA/hess-dl3-dr1/data/hess_dl3_dr1_obs_id_020136.fits.gz"
    )
    with mpl_plot_check():
        EventListPlotter().peek(events)


@requires_data()
def test_peek_fermi_allsky():
    events = EventList.read("$GAMMAPY_DATA/fermi-3fhl-gc/fermi-3fhl-gc-events.fits.gz")
    with mpl_plot_check():
        EventListPlotter().peek(events, allsky=True)
