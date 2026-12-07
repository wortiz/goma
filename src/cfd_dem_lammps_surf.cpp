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

#include "cfd_dem_lammps_surf.h"

#include <cstddef>

#ifdef GOMA_ENABLE_LAMMPS

#include "lammps/fix.h"
#include "lammps/lammps.h"
#include "lammps/modify.h"

extern "C" void *cfd_dem_lammps_fix_extract(void *lmp, const char *fix_id, const char *name,
                                            int *dim) {
  *dim = 0;
  if (lmp == nullptr)
    return nullptr;
  auto *lammps = static_cast<LAMMPS_NS::LAMMPS *>(lmp);
  LAMMPS_NS::Fix *fix = lammps->modify->get_fix_by_id(fix_id);
  if (fix == nullptr)
    return nullptr;
  int d = 0;
  void *ptr = fix->extract(name, d);
  *dim = d;
  return ptr;
}

#else

extern "C" void *cfd_dem_lammps_fix_extract(void *, const char *, const char *, int *dim) {
  *dim = 0;
  return nullptr;
}

#endif
