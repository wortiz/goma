#ifndef GOMA_MM_FILL_TURBULENT_H
#define GOMA_MM_FILL_TURBULENT_H

#ifdef EXTERN
#undef EXTERN
#endif

#ifdef GOMA_MM_FILL_TURBULENT_C
#define EXTERN
#else
#define EXTERN extern
#endif

#include "exo_struct.h"
#include "mm_as_structs.h"
#include "std.h"

EXTERN int assemble_spalart_allmaras(dbl time_value, /* current time */
                                     dbl tt,         /* parameter to vary time integration from
                                                      explicit (tt = 1) to implicit (tt = 0)    */
                                     dbl dt,         /* current time step size                    */
                                     const PG_DATA *pg_data);

EXTERN int assemble_k_omega_sst_modified(dbl time_value, /* current time */
                                         dbl tt,         /* parameter to vary time integration from
                                                            explicit (tt = 1) to implicit (tt = 0) */
                                         dbl dt,         /* current time step size */
                                         const PG_DATA *pg_data);

void compute_sst_blending(dbl *F1, dbl *F2);
dbl sst_viscosity(const dbl S, const dbl F2);
struct Exodus_Database;
struct Distributed_Processing_Information;
void sst_compute_wall_dy1(struct Exodus_Database *exo);
void sst_omega_wall_initialize(struct Exodus_Database *exo,
                               struct Distributed_Processing_Information *dpi,
                               double x[],
                               int imtrx);

#endif
