import torch
from typing import Dict, Union
from neuralhydrology.modelzoo.baseconceptualmodel import BaseConceptualModel
from neuralhydrology.utils.config import Config


class SHMGlacierSnowRouting(BaseConceptualModel):
    """SHM with an OGGM-consistent rain/snow ramp and a routed glacier store.

    Two changes to the original SHM (Acuña Espinoza et al.):

    * precipitation phase is split by a linear ramp instead of a hard 0 degC threshold::

          fac      = clip(1 - (t_mean - t_solid) / (t_liq - t_solid), 0, 1)
          snow     = prcp * fac
          liquid_p = prcp - snow

      with ``t_solid = 0 degC`` and ``t_liq = 2 degC``, matching the
      ``kwargs_for_TIModel_Sfc_Type = dict(t_melt=0, t_solid=0, t_liq=2)`` used to run the
      glacier mass-balance model (``MBsandbox/mbmod_daily_oneflowline.py``). The melt threshold
      (``snow_melt = t_mean * dd`` for ``t_mean > 0``) is unchanged, since it already matches
      OGGM's ``t_melt = 0``.

    * glacier melt fills a dedicated store ``sg`` that drains linearly with residence time
      ``kg``, representing proglacial and moraine storage, instead of reaching the outlet on the
      day it is produced::

          sg(t)   = sg(t-1) + M(t)
          qg(t)   = sg(t) / kg(t)
          Q(t)    = qf(t) + qi(t) + qb(t) + qg(t)

    The two changes are orthogonal: the ramp only affects how ``prcp`` is partitioned into the
    snow and liquid branches, the store only affects how the prescribed melt ``M`` reaches the
    outlet. Neither touches the other's inputs.

    The glacier branch is deliberately kept parallel to the conceptual reservoirs rather than
    injected upstream. Routing melt through the snow or unsaturated-zone modules would expose
    it to evapotranspiration and to two state-dependent nonlinearities (the ``f_thr`` rate
    threshold and ``psi = (su/sumax)**beta``), which would make the simulated streamflow
    non-additive in the melt input and break the counterfactual experiments this model exists
    to support. As implemented, the response is exactly linear in ``M``.

    ``kg`` must stay well below the spin-up length. Every sample is an independent run from
    an empty store over ``seq_length`` days, and only the last day is scored. The glacier
    runoff on that day therefore misses the melt older than the sequence, a fraction
    ``(1 - 1/kg)**(seq_length - 1)`` of the steady-state flow. With ``seq_length = 270`` this is
    1e-6 at kg = 20 d, 1e-4 at kg = 30 d and 1e-2 at kg = 60 d; the upper bound of 30 d is set
    for that reason as much as for physical plausibility. The existing ``si`` and ``sb``
    buckets are not reused for melt precisely because their upper bounds (100 d and 1000 d)
    are large relative to the spin-up.

    Note that daily ``dQ`` no longer equals daily ``M``: that difference *is* the storage.
    Mass-conservation checks against the prescribed melt must be made on seasonal or annual
    sums, where the residual is the change in reservoir content over the aggregation period.

    Parameters
    ----------
    cfg : Config
        The run configuration.

    References
    ----------
    .. [#] Ehret, U., van Pruijssen, R., Bortoli, M., Loritz, R., Azmi, E., and Zehe, E.: Adaptive clustering: reducing
        the computational costs of distributed (hydrological) modelling by exploiting time-variable similarity among
        model elements, Hydrology and Earth System Sciences, 24, 4389–4411, https://doi.org/10.5194/hess-24-4389-2020,
        2020.
    """

    def __init__(self, cfg: Config):
        super(SHMGlacierSnowRouting, self).__init__(cfg=cfg)

    def forward(self, x_conceptual: torch.Tensor,
                lstm_out: torch.Tensor) -> Dict[str, Union[torch.Tensor, Dict[str, torch.Tensor]]]:
        """Performs forward pass on the SHM model.

        In this forward pass, all elements of the batch are processed in  parallel.

        Parameters
        ----------
        x_conceptual: torch.Tensor
            Tensor of size [batch_size, time_steps, n_inputs]. The batch_size is associated with a certain basin and a
            certain prediction period. The time_steps refer to the number of time steps (e.g. days) that our conceptual
            model is going to be run for. The n_inputs refer to the dynamic forcings used to run the conceptual model
            (e.g. Precipitation, Temperature...)

        lstm_out: torch.Tensor
            Tensor of size [batch_size, time_steps, n_parameters]. The tensor comes from the data-driven model  and will
            be used to obtained the dynamic parameterization of the conceptual model

        Returns
        -------
        Dict[str, Union[torch.Tensor, Dict[str, torch.Tensor]]]
            - y_hat: torch.Tensor
                Simulated outflow
            - parameters: Dict[str, torch.Tensor]
                Dynamic parameterization of the conceptual model
            - internal_states: Dict[str, torch.Tensor]]
                Time-evolution of the internal states of the conceptual model
        """
        # get model parameters
        parameters = self._get_dynamic_parameters_conceptual(lstm_out=lstm_out)

        # initialize structures to store the information
        states, out = self._initialize_information(conceptual_inputs=x_conceptual)

        # initialize constants
        zero = torch.tensor(0.0, dtype=torch.float32, device=x_conceptual.device)
        one = torch.tensor(1.0, dtype=torch.float32, device=x_conceptual.device)
        klu = torch.tensor(0.90, requires_grad=False, dtype=torch.float32,
                           device=x_conceptual.device)  # land use correction factor [-]
        # rain/snow phase bounds, matching OGGM/MBsandbox's kwargs_for_TIModel_Sfc_Type
        t_solid = torch.tensor(0.0, dtype=torch.float32, device=x_conceptual.device)  # all snow at/below [degC]
        t_liq = torch.tensor(2.0, dtype=torch.float32, device=x_conceptual.device)  # all rain at/above [degC]

        # auxiliary vectors to accelerate the execution of the hydrological model
        t_mean = (x_conceptual[:, :, 2] + x_conceptual[:, :, 3]) / 2
        temp_mask = t_mean < 0
        snow_melt = t_mean * parameters['dd']
        snow_melt[temp_mask] = zero
        # solid fraction of precipitation: linear ramp between t_solid and t_liq, matching OGGM/MBsandbox's
        # `fac = 1 - (temp - t_solid) / (t_liq - t_solid)` instead of a hard 0 degC threshold
        snow_frac = torch.clamp(one - (t_mean - t_solid) / (t_liq - t_solid), min=zero, max=one)
        # solid precipitation (snow):
        snow = x_conceptual[:, :, 0] * snow_frac
        # liquid precipitation:
        liquid_p = x_conceptual[:, :, 0] - snow
        # permanent wilting point use in ET:
        pwp = torch.tensor(0.8, dtype=torch.float32, device=x_conceptual.device) * parameters['sumax']

        # Storages
        ss = torch.tensor(self.initial_states['ss'], dtype=torch.float32,
                          device=x_conceptual.device).repeat(x_conceptual.shape[0])
        sf = torch.tensor(self.initial_states['sf'], dtype=torch.float32,
                          device=x_conceptual.device).repeat(x_conceptual.shape[0])
        su = torch.tensor(self.initial_states['su'], dtype=torch.float32,
                          device=x_conceptual.device).repeat(x_conceptual.shape[0])
        si = torch.tensor(self.initial_states['si'], dtype=torch.float32,
                          device=x_conceptual.device).repeat(x_conceptual.shape[0])
        sb = torch.tensor(self.initial_states['sb'], dtype=torch.float32,
                          device=x_conceptual.device).repeat(x_conceptual.shape[0])
        sg = torch.tensor(self.initial_states['sg'], dtype=torch.float32,
                          device=x_conceptual.device).repeat(x_conceptual.shape[0])

        # run hydrological model for each time step
        for j in range(x_conceptual.shape[1]):
            # Snow module --------------------------
            qs_out = torch.minimum(ss, snow_melt[:, j])
            ss = ss - qs_out + snow[:, j]
            qsp_out = qs_out + liquid_p[:, j]

            # Split snowmelt+rainfall into inflow to fastflow reservoir and unsaturated reservoir ------
            qf_in = torch.maximum(zero, qsp_out - parameters['f_thr'][:, j])
            qu_in = torch.minimum(qsp_out, parameters['f_thr'][:, j])

            # Fastflow module ----------------------
            sf = sf + qf_in
            qf_out = sf / parameters['kf'][:, j]
            sf = sf - qf_out

            # Unsaturated zone----------------------
            psi = (su / parameters['sumax'][:, j])**parameters['beta'][:, j]  # [-]
            su_temp = su + qu_in * (1 - psi)
            su = torch.minimum(su_temp, parameters['sumax'][:, j])
            qu_out = qu_in * psi + torch.maximum(zero, su_temp - parameters['sumax'][:, j])  # [mm]
            # Evapotranspiration -------------------
            ktetha = su / parameters['sumax'][:, j]
            et_mask = su <= pwp[:, j]
            ktetha[~et_mask] = one
            ret = x_conceptual[:, j, 1] * klu * ktetha  # [mm]
            su = torch.maximum(zero, su - ret)  # [mm]

            # Interflow reservoir ------------------
            qi_in = qu_out * parameters['perc'][:, j]  # [mm]
            si = si + qi_in  # [mm]
            qi_out = si / parameters['ki'][:, j]  # [mm]
            si = si - qi_out  # [mm]

            # Baseflow reservoir -------------------
            qb_in = qu_out * (1.0 - parameters['perc'][:, j])  # [mm]
            sb = sb + qb_in  # [mm]
            qb_out = sb / parameters['kb'][:, j]  # [mm]
            sb = sb - qb_out

            # Glacier reservoir --------------------
            # Melt bypasses the snow, soil and ET modules, so the branch has no losses and no
            # state-dependent partitioning and stays exactly linear in the melt input.
            sg = sg + x_conceptual[:, j, 4]  # [mm]
            qg_out = sg / parameters['kg'][:, j]  # [mm]
            sg = sg - qg_out

            # Store time evolution of the internal states
            states['ss'][:, j] = ss
            states['sf'][:, j] = sf
            states['su'][:, j] = su
            states['si'][:, j] = si
            states['sb'][:, j] = sb
            states['sg'][:, j] = sg

            # total outflow
            out[:, j, 0] = qf_out + qi_out + qb_out + qg_out  # glacier runoff bypasses soil/ET

        return {'y_hat': out, 'parameters': parameters, 'internal_states': states}

    @property
    def initial_states(self):
        # 'sg' starts empty: the glacier store is fed only by melt, so a non-zero initial
        # value would inject water that never entered the model as melt.
        return {'ss': 0.0, 'sf': 1.0, 'su': 5.0, 'si': 10.0, 'sb': 15.0, 'sg': 0.0}

    @property
    def parameter_ranges(self):
        # 'kg' is bounded well below the spin-up length; see the class docstring.
        return {
            'dd': [0.0, 10.0],
            'f_thr': [10.0, 60.0],
            'sumax': [20.0, 700.0],
            'beta': [1.0, 6.0],
            'perc': [0.0, 1.0],
            'kf': [1.0, 20.0],
            'ki': [1.0, 100.0],
            'kb': [10.0, 1000.0],
            'kg': [1.0, 30.0]
        }
