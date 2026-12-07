/************************************************************************ *
* Goma - Multiphysics finite element software                             *
* Sandia National Laboratories                                            *
*                                                                         *
* Copyright (c) Goma Developers, National Technology & Engineering        *
*               Solutions of Sandia, LLC (NTESS)                          *
*                                                                         *
* Under the terms of Contract DE-NA0003525, the U.S. Government retains   *
* certain rights in this software.                                        *
*                                                                         *
* This software is distributed under the GNU General Public License.      *
* See LICENSE file.                                                       *
\************************************************************************/

#ifndef GOMA_AD_FILL_H
#define GOMA_AD_FILL_H

#ifdef GOMA_ENABLE_SACADO

#ifdef __cplusplus
extern "C" {
#endif

#include "exo_struct.h"
#include "mm_as_structs.h"
#include "mm_fill_fill.h"
#include "std.h"

int ad_assemble_fill(double tt,
                     double dt,
                     const PG_DATA *pg_data,
                     const int applied_eqn,
                     double xi[3],
                     Exo_DB *exo,
                     double time,
                     struct LS_Mass_Lumped_Penalty *mass_lumped_penalty);

#ifdef __cplusplus
}
#endif

#endif // GOMA_ENABLE_SACADO
#endif // GOMA_AD_FILL_H
