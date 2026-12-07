***************************
Turbulence Omega Floor
***************************

::

	Turbulence Omega Floor = <float>

-----------------------
Description / Usage
-----------------------

This optional card sets the minimum value of the specific dissipation rate
(``TURB_OMEGA``) for the k-omega SST turbulence model.

<float>
    Positive floor value for omega. The default is 1.0e-8.

After each converged time step, nodal values of ``TURB_OMEGA`` below the floor
are reset to the floor and negative ``TURB_K`` values are reset to zero. The
same floor bounds omega in the SST assembly, the blending functions, and the
eddy viscosity.

------------
Examples
------------

This is a sample card:
::

    Turbulence Omega Floor = 2.9

-------------------------
Technical Discussion
-------------------------

The SST cross-diffusion term scales as 1/omega and the eddy viscosity as
k/omega, so omega values near zero make the equations singular. A floor of
roughly 1e-3 to 1e-2 times the free-stream omega is usually a good choice.
The default is very small and may not stop large residuals where omega
undershoots.

--------------
References
--------------
