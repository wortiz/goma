*********************************
Turbulence Omega Log Formulation
*********************************

::

	Turbulence Omega Log Formulation = {yes | no}

-----------------------
Description / Usage
-----------------------

This optional card selects the unknown solved for the specific dissipation rate
of the k-omega SST turbulence model.

yes
    The ``TURB_OMEGA`` unknown is :math:`\tilde{\omega} = \ln \omega`.
    Requires ``Use AutoDiff Assembly = yes``.

no
    The ``TURB_OMEGA`` unknown is :math:`\omega` (default).

With the log formulation every value of the unknown gives a positive
:math:`\omega = e^{\tilde{\omega}}`, so Newton iterates cannot produce the
negative or near-zero :math:`\omega` that makes the eddy viscosity
:math:`k/\omega` and the cross-diffusion term singular. The turbulent kinetic
energy is clipped at zero only in the production term and the eddy viscosity;
the destruction term uses the unclipped value so that a negative ``TURB_K`` is
driven back to zero.

All ``TURB_OMEGA`` input and output values are then :math:`\ln \omega`. This
includes Dirichlet boundary conditions, ``Initialize`` cards, initial guesses
read from EXODUS files, and the ``TURB_OMEGA`` nodal output.
``OMEGA_WALL_FUNC`` and ``Turbulence Omega Wall Initialize`` handle the
logarithm internally. ``Turbulence Omega Floor`` still bounds :math:`\omega`
in the assembly, but no post-step floor is applied to :math:`\ln \omega`.

------------
Examples
------------

This is a sample card, with an inflow :math:`\omega = 2.23`, given as
:math:`\ln 2.23 = 0.802`:
::

    Turbulence Omega Log Formulation = yes

    BC = TURB_OMEGA NS 3 0.802

-------------------------
Technical Discussion
-------------------------

Dividing the :math:`\omega` equation by :math:`\omega` gives the transport
equation for :math:`\tilde{\omega}`

.. math::

   \rho \frac{D \tilde{\omega}}{D t} = \frac{\gamma \rho \tilde{P}}{\mu_t} e^{-\tilde{\omega}}
   - \beta \rho e^{\tilde{\omega}}
   + \nabla \cdot \left[ (\mu + \sigma_\omega \mu_t) \nabla \tilde{\omega} \right]
   + (\mu + \sigma_\omega \mu_t) \nabla \tilde{\omega} \cdot \nabla \tilde{\omega}
   + 2 (1 - F_1) \rho \sigma_{\omega 2} e^{-\tilde{\omega}} \nabla k \cdot \nabla \tilde{\omega}

where :math:`\tilde{P}` is the limited production.

The logarithm also varies much more smoothly than :math:`\omega` near walls,
where :math:`\omega \sim 6 \nu / (\beta_1 y^2)`. This reduces the
undershoots of continuous Galerkin elements next to the large wall value.

--------------
References
--------------

Bassi, F., Crivellini, A., Rebay, S. and Savini, M. "Discontinuous Galerkin
solution of the Reynolds-averaged Navier-Stokes and k-omega turbulence model
equations." Computers & Fluids 34.4-5 (2005): 507-540.
