**********************************
Turbulence Omega Wall Initialize
**********************************

::

	Turbulence Omega Wall Initialize = {yes | no}

-----------------------
Description / Usage
-----------------------

This optional card raises the initial specific dissipation rate
(``TURB_OMEGA``) of the k-omega SST model to the near wall asymptote

.. math::

   \omega = \frac{6 \nu}{\beta_1 d^2}

at every node with wall distance :math:`d > 0`, where :math:`\beta_1 = 0.075`
and :math:`\nu` is the CONSTANT viscosity divided by the CONSTANT density of
the material. Nodes where the initial guess is already larger keep their
value. It requires ``Turbulence Calculate Wall Distance = yes``, and it is
applied once, after the initial guess and ``Initialize`` cards.

yes
    Raise the initial omega near walls.

no
    Leave the initial guess unchanged (default).

With ``Turbulence Omega Log Formulation = yes`` the value set is
:math:`\ln(6 \nu / (\beta_1 d^2))`.

------------
Examples
------------

This is a sample card:
::

    Turbulence Omega Wall Initialize = yes

-------------------------
Technical Discussion
-------------------------

``OMEGA_WALL_FUNC`` sets a wall value that is many orders of magnitude larger
than a typical free-stream omega. Starting from a uniform omega, the first
Newton iterations undershoot strongly next to the wall. A profile that already
follows the viscous sublayer solution avoids this.

--------------
References
--------------

Wilcox, D. C. Turbulence Modeling for CFD. 3rd ed., DCW Industries, 2006.
