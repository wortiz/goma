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
density), :math:`\beta_1 = 0.075`, and :math:`\Delta y_1` is the height of the
first element off the wall. It requires ``Use AutoDiff Assembly = yes``.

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
    :math:`\Delta y_1`, the height of the first element normal to the wall.
    Must be positive.

------------
**Examples**
------------

The following is a sample input card:
::

   BC = OMEGA_WALL_FUNC SS 1 2.5e-4

-------------------------
**Technical Discussion**
-------------------------

Use ``BC = TURB_K NS <bc_id> 0.`` on the same wall. The wall value is
sensitive to :math:`\Delta y_1`, so it should match the mesh.

--------------
**References**
--------------

Menter, F. R. "Two-equation eddy-viscosity turbulence models for engineering
applications." AIAA Journal 32.8 (1994): 1598-1605.
