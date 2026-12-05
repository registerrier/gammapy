# Licensed under a 3-clause BSD style license - see LICENSE.rst
import numpy as np
import astropy.units as u
from astropy.visualization import quantity_support
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from gammapy.maps import MapAxis, WcsGeom, WcsNDMap
from gammapy.maps.axes import UNIT_STRING_FORMAT
from ..core import BasePlotter

__all__ = ["EventListPlotter"]


class EventListPlotter(BasePlotter):
    """Plotter for `~gammapy.data.EventList` objects.

    A plotter carries a local matplotlib configuration and exposes plotting
    methods that receive the `~gammapy.data.EventList` to plot as an
    argument. It keeps no reference to a data object.

    Parameters
    ----------
    rc_params : dict, optional
        Mapping of `matplotlib.rcParams` keys to values. Entries are
        validated when set and applied while plotting. Default is None.

    Examples
    --------
    >>> from gammapy.data import EventList
    >>> from gammapy.visualization.plotters.data import EventListPlotter
    >>> filename = "$GAMMAPY_DATA/hess-dl3-dr1/data/hess_dl3_dr1_obs_id_023523.fits.gz"
    >>> events = EventList.read(filename)
    >>> plotter = EventListPlotter(rc_params={"axes.labelsize": 14})
    >>> plotter.peek(events)  # doctest: +SKIP
    """

    @staticmethod
    def _energy_axis(events):
        """Default energy axis used for plotting: 50 log bins over the event energy range."""
        energy = events.energy
        return MapAxis.from_energy_bounds(
            energy_min=energy.min(), energy_max=energy.max(), nbin=50
        )

    @staticmethod
    def _center(events):
        """Default plot center: pointing position, or median position for non-pointed data."""
        if events.is_pointed_observation:
            return events.pointing_radec
        return events.galactic_median

    @staticmethod
    def _width(events):
        """Default plot width: twice the maximum event offset from the plot center."""
        if events.is_pointed_observation:
            offset = events.offset
        else:
            offset = events.offset_from_median
        return 2 * offset.max()

    def _counts_geom(self, events, allsky=False):
        """Geometry of the quick look counts map."""
        if allsky:
            return WcsGeom.create(
                npix=(360, 180), binsz=1.0, proj="AIT", frame="galactic"
            )

        return WcsGeom.create(
            width=self._width(events),
            binsz=0.05,
            proj="TAN",
            frame="galactic",
            skydir=self._center(events),
        )

    def _counts_image(self, events, allsky=False):
        """Smoothed counts map of the events.

        This duplicates ``EventList._counts_image``, which is also used by
        ``Observation.peek``. A future ``ObservationPlotter`` should use this
        version once the plotting code is removed from `~gammapy.data.EventList`.
        """
        m = WcsNDMap(self._counts_geom(events, allsky=allsky))
        m.fill_by_coord(events.radec)
        return m.smooth(width=0.5)

    def plot_energy(self, events, ax=None, **kwargs):
        """Plot counts as a function of energy.

        Parameters
        ----------
        events : `~gammapy.data.EventList`
            Event list.
        ax : `~matplotlib.axes.Axes`, optional
            Matplotlib axes. Default is None.
        **kwargs : dict, optional
            Keyword arguments passed to `~matplotlib.pyplot.hist`.

        Returns
        -------
        ax : `~matplotlib.axes.Axes`
            Matplotlib axes.
        """
        with self._rc_context():
            ax = plt.gca() if ax is None else ax

            energy_axis = self._energy_axis(events)

            kwargs.setdefault("log", True)
            kwargs.setdefault("histtype", "step")
            kwargs.setdefault("bins", energy_axis.edges)

            with quantity_support():
                ax.hist(events.energy, **kwargs)

            energy_axis.format_plot_xaxis(ax=ax)
            ax.set_ylabel("Counts")
            ax.set_yscale("log")
            return ax

    def plot_time(self, events, ax=None, **kwargs):
        """Plot an event rate time curve.

        Parameters
        ----------
        events : `~gammapy.data.EventList`
            Event list.
        ax : `~matplotlib.axes.Axes`, optional
            Matplotlib axes. Default is None.
        **kwargs : dict, optional
            Keyword arguments passed to `~matplotlib.pyplot.errorbar`.

        Returns
        -------
        ax : `~matplotlib.axes.Axes`
            Matplotlib axes.
        """
        with self._rc_context():
            ax = plt.gca() if ax is None else ax

            # Note the events are not necessarily in time order
            delta_time = events.time - np.min(events.time)
            if hasattr(delta_time, "mask"):
                delta_time = delta_time[~delta_time.mask].unmasked

            ax.set_xlabel(f"Time [{u.s.to_string(UNIT_STRING_FORMAT)}]")
            ax.set_ylabel("Counts")
            y, x_edges = np.histogram(delta_time.to("s"), bins=20)

            xerr = np.diff(x_edges) / 2
            x = x_edges[:-1] + xerr
            yerr = np.sqrt(y)

            kwargs.setdefault("fmt", "none")

            ax.errorbar(x=x, y=y, xerr=xerr, yerr=yerr, **kwargs)
            return ax

    def plot_offset2_distribution(
        self, events, ax=None, center=None, max_percentile=98, **kwargs
    ):
        """Plot offset^2 distribution of the events.

        The distribution shown in this plot is for this quantity::

            offset = center.separation(events.radec).deg
            offset2 = offset**2

        Note that this method is just for a quicklook plot.

        Parameters
        ----------
        events : `~gammapy.data.EventList`
            Event list.
        ax : `~matplotlib.axes.Axes`, optional
            Matplotlib axes. Default is None.
        center : `~astropy.coordinates.SkyCoord`, optional
            Center position for the offset^2 distribution.
            Default is the observation pointing position, or the median
            event position for non-pointed observations.
        max_percentile : float, optional
            Percentile of the offset^2 distribution used to define the
            maximum offset^2 value. Default is 98.
        **kwargs : dict, optional
            Extra keyword arguments are passed to `~matplotlib.pyplot.hist`.

        Returns
        -------
        ax : `~matplotlib.axes.Axes`
            Matplotlib axes.

        Examples
        --------
        >>> import numpy as np
        >>> from astropy import units as u
        >>> from astropy.coordinates import SkyCoord
        >>> from gammapy.data import EventList
        >>> from gammapy.visualization.plotters.data import EventListPlotter
        >>> filename = (
        ...     "$GAMMAPY_DATA/hess-dl3-dr1/data/hess_dl3_dr1_obs_id_023523.fits.gz"
        ... )
        >>> events = EventList.read(filename)
        >>> plotter = EventListPlotter()

        Plot the offset^2 distribution wrt. the observation pointing position
        (commonly used to check the background spatial distribution):

        >>> plotter.plot_offset2_distribution(events)  # doctest: +SKIP

        Plot the offset^2 distribution wrt. the Crab pulsar position, with
        30 bins ranging from 0 to (0.3 deg)^2:

        >>> center = SkyCoord(83.63307, 22.01449, unit="deg")
        >>> bins = np.linspace(start=0, stop=0.3**2, num=30) * u.deg**2
        >>> plotter.plot_offset2_distribution(
        ...     events, center=center, bins=bins
        ... )  # doctest: +SKIP
        """
        with self._rc_context():
            ax = plt.gca() if ax is None else ax

            if center is None:
                center = self._center(events)

            offset2 = center.separation(events.radec) ** 2
            max2 = np.percentile(offset2, q=max_percentile)

            kwargs.setdefault("histtype", "step")
            kwargs.setdefault("bins", 30)
            kwargs.setdefault("range", (0.0, max2.value))

            with quantity_support():
                ax.hist(offset2, **kwargs)

            ax.set_xlabel(
                rf"Offset$^2$ [{ax.xaxis.units.to_string(UNIT_STRING_FORMAT)}]"
            )
            ax.set_ylabel("Counts")
            return ax

    def plot_energy_offset(self, events, ax=None, center=None, **kwargs):
        """Plot counts histogram with energy and offset axes.

        Parameters
        ----------
        events : `~gammapy.data.EventList`
            Event list.
        ax : `~matplotlib.axes.Axes`, optional
            Matplotlib axes. Default is None.
        center : `~astropy.coordinates.SkyCoord`, optional
            Sky coordinate from which the offset is computed. Default is the
            observation pointing position, or the median event position for
            non-pointed observations.
        **kwargs : dict, optional
            Keyword arguments forwarded to `~matplotlib.pyplot.pcolormesh`.

        Returns
        -------
        ax : `~matplotlib.axes.Axes`
            Matplotlib axes.
        """
        with self._rc_context():
            ax = plt.gca() if ax is None else ax

            if center is None:
                center = self._center(events)

            energy_axis = self._energy_axis(events)

            offset = center.separation(events.radec)
            offset_axis = MapAxis.from_bounds(
                0 * u.deg, offset.max(), nbin=30, name="offset"
            )

            counts = np.histogram2d(
                x=events.energy,
                y=offset,
                bins=(energy_axis.edges, offset_axis.edges),
            )[0]

            kwargs.setdefault("norm", LogNorm())

            with quantity_support():
                ax.pcolormesh(energy_axis.edges, offset_axis.edges, counts.T, **kwargs)

            energy_axis.format_plot_xaxis(ax=ax)
            offset_axis.format_plot_yaxis(ax=ax)
            return ax

    def plot_image(self, events, ax=None, allsky=False, **kwargs):
        """Quick look counts map sky plot.

        Parameters
        ----------
        events : `~gammapy.data.EventList`
            Event list.
        ax : `~astropy.visualization.wcsaxes.WCSAxes`, optional
            WCS axes. If None, axes with the projection of the counts map
            are created on the current figure. Default is None.
        allsky : bool, optional
            Whether to plot on an all-sky geometry. Default is False.
        **kwargs : dict, optional
            Keyword arguments passed to `~gammapy.maps.WcsNDMap.plot`.

        Returns
        -------
        ax : `~astropy.visualization.wcsaxes.WCSAxes`
            WCS axes.
        """
        with self._rc_context():
            m = self._counts_image(events, allsky=allsky)
            kwargs.setdefault("stretch", "sqrt")
            return m.plot(ax=ax, **kwargs)

    def peek(self, events, allsky=False, figsize=None):
        """Quick look plots.

        This method creates a figure with five subplots for ``allsky=False``:

        * 2D counts map
        * Offset squared distribution of the events
        * Counts 2D histogram plot : full field of view offset versus energy
        * Counts spectrum plot : counts as a function of energy
        * Event rate time plot : counts as a function of time

        If ``allsky=True`` the first three subplots are replaced by an all-sky
        map of the counts.

        Parameters
        ----------
        events : `~gammapy.data.EventList`
            Event list.
        allsky : bool, optional
            Whether to look at the events all-sky. Default is False.
        figsize : tuple, optional
            Size of the figure. Default is None, which gives (8, 8) for
            ``allsky=True`` and (12, 8) otherwise.
        """
        with self._rc_context():
            if allsky:
                gs = gridspec.GridSpec(nrows=2, ncols=2)
                figsize = (8, 8) if figsize is None else figsize
            else:
                gs = gridspec.GridSpec(nrows=2, ncols=3)
                figsize = (12, 8) if figsize is None else figsize

            fig = plt.figure(figsize=figsize)

            ax_energy = fig.add_subplot(gs[1, 0])
            self.plot_energy(events, ax=ax_energy)

            if not allsky:
                ax_offset = fig.add_subplot(gs[0, 1])
                self.plot_offset2_distribution(events, ax=ax_offset)
                ax_energy_offset = fig.add_subplot(gs[0, 2])
                self.plot_energy_offset(events, ax=ax_energy_offset)

            ax_time = fig.add_subplot(gs[1, 1])
            self.plot_time(events, ax=ax_time)

            geom = self._counts_geom(events, allsky=allsky)
            spec = gs[0, :] if allsky else gs[0, 0]
            ax_image = fig.add_subplot(spec, projection=geom.wcs)
            self.plot_image(events, ax=ax_image, allsky=allsky, vmin=0)

            plt.subplots_adjust(wspace=0.3)
