/************************************************************************ *
* Goma - Multiphysics finite element software                             *
* Sandia National Laboratories                                            *
*                                                                         *
* Copyright (c) 2026 Goma Developers, National Technology & Engineering   *
*               Solutions of Sandia, LLC (NTESS)                          *
*                                                                         *
* Under the terms of Contract DE-NA0003525, the U.S. Government retains   *
* certain rights in this software.                                        *
*                                                                         *
* This software is distributed under the GNU General Public License.      *
* See LICENSE file.                                                       *
\************************************************************************/

/*
 * C access to LAMMPS Fix::extract(), which the LAMMPS C library interface does not expose.
 * Used by the CFD-DEM coupler to drive GRANSURF "fix surface/global" walls with
 * "fix_modify <id> move <mols> external" (per-point positions/velocities set from Goma).
 */

#ifndef GOMA_CFD_DEM_LAMMPS_SURF_H
#define GOMA_CFD_DEM_LAMMPS_SURF_H

#ifdef __cplusplus
extern "C" {
#endif

/* Returns fix->extract(name, dim) for the fix with ID fix_id, or NULL if either is missing. */
void *cfd_dem_lammps_fix_extract(void *lmp, const char *fix_id, const char *name, int *dim);

#ifdef __cplusplus
}
#endif

#endif /* GOMA_CFD_DEM_LAMMPS_SURF_H */
