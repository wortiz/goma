***************
OMEGA_WALL_FUNC
***************

::

	BC = OMEGA_WALL_FUNC SS <bc_id> <float1>

-----------------------
**Description / Usage**
-----------------------

**(PCC/TURB_OMEGA)**

This collocated boundary condition sets the specific dissipation rate
(``TURB_OMEGA``) at a no-slip wall for the k-omega SST turbulence model,
using the wall value from Menter (1994):

.. math::

   \omega_w = \frac{60 \nu}{\beta_1 \Delta y_1^2}

Here :math:`\nu` is the molecular kinematic viscosity (viscosity divided by
density), :math:`\beta_1 = 0.075`, and :math:`\Delta y_1` is the wall
distance of the first node off the wall (half the first element height for
quadratic elements). It requires ``Use AutoDiff Assembly = yes``.
With ``Turbulence Omega Log Formulation = yes`` the condition sets
``TURB_OMEGA`` to :math:`\ln \omega_w`.

OMEGA_WALL_FUNC
    Name of the boundary condition (<bc_name>).

SS
    Type of boundary condition (<bc_type>), where **SS** denotes side set in
    the EXODUS II database.

<bc_id>
    The boundary flag identifier, an integer associated with <bc_type> that
    identifies the boundary location (side set in EXODUS II) in the problem
    domain.

<float1>
    :math:`\Delta y_1`, the wall distance of the first node off the wall.
    A value :math:`\le 0` computes :math:`\Delta y_1` from the mesh at each
    wall node (recommended), which requires
    ``Turbulence Calculate Wall Distance = yes``.

------------
**Examples**
------------

The following is a sample input card:
::

   BC = OMEGA_WALL_FUNC SS 1 0

which takes :math:`\Delta y_1` from the mesh, or with a fixed spacing
::

   BC = OMEGA_WALL_FUNC SS 1 2.5e-4

-------------------------
**Technical Discussion**
-------------------------

Use ``BC = TURB_K NS <bc_id> 0.`` on the same wall. The wall value is
sensitive to :math:`\Delta y_1`, so it should match the mesh. A fixed value
is only appropriate when the first wall spacing is the same on every wall of
the side set; on walls with different spacing, such as the floor and the step
face of a backward-facing step, a fixed value gives a wall :math:`\omega` that
is wrong by the square of the spacing ratio and makes the Galerkin solution
undershoot next to the wall.

With the automatic spacing, :math:`\Delta y_1` at a wall node is the smallest
wall distance of the off-wall nodes of the elements containing it. Only nodes
that carry ``TURB_OMEGA`` count, so for linear :math:`\omega` on quadratic
elements the spacing is that of the element corners. At a corner between walls
of different spacing the smaller spacing is used.

--------------
**References**
--------------

Menter, F. R. "Two-equation eddy-viscosity turbulence models for engineering
applications." AIAA Journal 32.8 (1994): 1598-1605.
