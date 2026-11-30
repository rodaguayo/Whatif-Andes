"""
Water stress index (WSI) over the glacier-melt season.

The WSI (consumptive use / natural availability) is computed per calendar month in
``postprocessing/water_stress_analysis.ipynb``. The what-if change in WSI is summarised over
the season in which glacier loss matters, defined per basin as the month with the highest
historical glacier melt plus the month on either side. A single calendar window (e.g.
Jan-Mar) misses the Outer tropics, where the melt peak falls in Oct-Dec.
"""

import numpy as np
import pandas as pd
import xarray as xr


def glacier_melt_peak_month(glacier_melt, default_month=2):
    """
    Month of the highest historical glacier melt in each basin.

    Parameters
    ----------
    glacier_melt : xr.DataArray
        Daily glacier melt with dimensions ``gauge_id`` and ``date``
        (e.g. ``data/glacier/run_output_historical.nc``).
    default_month : int, optional
        Peak month assigned to basins without glacier melt, by default 2 (so their season
        is Jan-Mar).

    Returns
    -------
    pd.Series
        Peak month (1-12) indexed by ``gauge_id`` (str). Basins absent from *glacier_melt*
        are not included; use :func:`melt_season_months` with *default_month* for them.
    """
    clim = glacier_melt.groupby("date.month").mean().transpose("gauge_id", "month")
    clim = clim.to_pandas()
    clim.index = clim.index.astype(str)

    peak = clim.idxmax(axis=1).astype(int)
    peak[~(clim.max(axis=1) > 0)] = default_month
    return peak.rename("melt_peak_month")


def melt_season_months(peak_month, window=3):
    """
    Months of a season of *window* months centred on *peak_month*.

    Parameters
    ----------
    peak_month : int
        Central month (1-12).
    window : int, optional
        Season length in months (odd), by default 3.

    Returns
    -------
    list of int
        Months in the season, wrapping around the year (e.g. 12 -> [11, 12, 1]).
    """
    half = window // 2
    return [(peak_month - 1 + k) % 12 + 1 for k in range(-half, half + 1)]


def wsi_change_melt_season(wsi, glacier_melt, window=3, default_month=2):
    """
    Change in WSI over each basin's glacier-melt season, relative to historical.

    Parameters
    ----------
    wsi : pd.DataFrame
        Long table with columns ``scenario``, ``month``, ``gauge_id`` and ``WSI``
        (``data/hydro/water_stress.parquet``). Must include the ``historical`` scenario.
    glacier_melt : xr.DataArray
        Historical daily glacier melt per basin, see :func:`glacier_melt_peak_month`.
    window : int, optional
        Season length in months, by default 3.
    default_month : int, optional
        Peak month for basins without glacier melt, by default 2 (Jan-Mar).

    Returns
    -------
    pd.DataFrame
        Indexed by ``gauge_id`` (str), with one column ``WSI_<scenario>`` per scenario giving
        the change in seasonal-mean WSI relative to historical (%), and ``melt_peak_month``.
    """
    wsi = wsi.assign(gauge_id=wsi["gauge_id"].astype(str))
    table = wsi.pivot_table(index="gauge_id", columns=["scenario", "month"], values="WSI")

    peak = glacier_melt_peak_month(glacier_melt, default_month=default_month)
    peak = peak.reindex(table.index).fillna(default_month).astype(int)

    # boolean mask (gauge_id x month) of the months in each basin's season
    season = pd.DataFrame(False, index=table.index, columns=range(1, 13))
    for month in range(1, 13):
        season.loc[peak == month, melt_season_months(month, window)] = True

    seasonal = {}
    for scenario in table.columns.get_level_values("scenario").unique():
        values = table[scenario].reindex(columns=range(1, 13))
        seasonal[scenario] = values.where(season).mean(axis=1)
    seasonal = pd.DataFrame(seasonal)

    change = seasonal.div(seasonal["historical"], axis=0).sub(1).mul(100)
    change = change.replace([np.inf, -np.inf], np.nan)
    change.columns = "WSI_" + change.columns
    change["melt_peak_month"] = peak
    return change


def load_wsi_change_melt_season(
    wsi_path="data/hydro/water_stress.parquet",
    melt_path="data/glacier/run_output_historical.nc",
    **kwargs,
):
    """
    Read the WSI table and historical glacier melt, and call :func:`wsi_change_melt_season`.

    Parameters
    ----------
    wsi_path : str, optional
        Monthly WSI table, by default ``data/hydro/water_stress.parquet``.
    melt_path : str, optional
        Historical glacier run output, by default ``data/glacier/run_output_historical.nc``.
    **kwargs
        Passed to :func:`wsi_change_melt_season`.

    Returns
    -------
    pd.DataFrame
        See :func:`wsi_change_melt_season`.
    """
    wsi = pd.read_parquet(wsi_path)
    with xr.open_dataset(melt_path) as ds:
        glacier_melt = ds["glacier_melt"].load()
    return wsi_change_melt_season(wsi, glacier_melt, **kwargs)
