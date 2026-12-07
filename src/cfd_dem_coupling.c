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
 * Goma <-> LAMMPS CFD-DEM coupler.
 *
 * Both codes run on MPI_COMM_WORLD and take turns.  The first version gathers every
 * particle onto every rank (lammps_gather_concat), which is simple and robust for
 * moderate particle counts; replace with a spatially distributed exchange if needed.
 *
 * Parallel bookkeeping relies on Goma's ghost layer: every element touching an owned node
 * is present locally, so depositing every particle into every local element it lies in
 * gives *complete* sums on owned nodes.  Owned values are then pushed to external nodes
 * with exchange_node().  A particle's drag is computed once, by the rank owning the
 * element that contains it (dpi->elem_owner), and shared with MPI_Allreduce.
 *
 * Deposition (eps and reaction force) uses element vertex (linear) shape functions and
 * lumped vertex volumes; see cfd_dem_util.h for why.  Values at higher-order nodes
 * (midside, face, center) are interpolated from the vertices.
 */

#include "cfd_dem_coupling.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mm_eh.h"
#include "std.h"

/* Input specs live here so they exist with or without LAMMPS. */
static struct Cfd_Dem_Specs cfd_dem_storage = {
    .enabled = FALSE,
    .lammps_input = "",
    .dem_max_dt = -1.0,
    .drag_model = CFD_DEM_DRAG_DI_FELICE,
    .coupling_mode = CFD_DEM_COUPLE_TWO_WAY,
    .fix_id = "cfd_drag",
    .eps_min = 0.35,
    .depth_2d = -1.0,
    .drag_field_names = {"DEM_FX", "DEM_FY", "DEM_FZ"},
    .drag_field_index = {-1, -1, -1},
    .num_wall_ss = 0,
    .wall_args = "",
};
struct Cfd_Dem_Specs *cfd_dem = &cfd_dem_storage;

#ifdef GOMA_ENABLE_LAMMPS

#include <mpi.h>

#include "cfd_dem_lammps_surf.h"
#include "cfd_dem_util.h"
#include "density.h"
#include "dp_comm.h"
#include "el_elm.h"
#include "el_elm_info.h"
#include "el_geom.h"
#include "load_field_variables.h"
#include "mm_as.h"
#include "mm_as_alloc.h"
#include "mm_as_structs.h"
#include "mm_fill_ptrs.h"
#include "mm_fill_util.h"
#include "mm_mp.h"
#include "mm_mp_structs.h"
#include "mm_unknown_map.h"
#include "mm_viscosity.h"
#include "rd_mesh.h"
#include "rf_fem.h"
#include "rf_fem_const.h"
#include "rf_io.h"
#include "rf_mp.h"
#include "rf_solve.h"

#include "lammps/library.h"

/* ------------------------------------------------------------------------- */
/* coupler state                                                             */
/* ------------------------------------------------------------------------- */

typedef struct {
  void *lmp;       /* LAMMPS handle                                     */
  int lmp_dim;     /* LAMMPS dimension (2 or 3)                         */
  int dim;         /* goma mesh dimension                               */
  int first_run;   /* next LAMMPS run needs "pre yes"                   */
  double last_dt;  /* last DEM timestep set                             */
  double depth;    /* out-of-plane depth multiplying 2D mesh volumes     */
  Exo_DB *exo;
  Dpi *dpi;

  /* mesh: per local element */
  int num_elems;
  int *shape;          /* element shape (TRIANGLE, QUADRILATERAL, ...)  */
  int *nverts;         /* vertices per element                          */
  double (*bbox)[6];   /* lo[3], hi[3]                                   */
  int *hi_ptr;         /* CSR into hi_node/hi_wt: higher-order nodes    */
  int *hi_node;        /* local node id                                 */
  double *hi_wt;       /* CFD_DEM_MAX_VERTS weights per entry           */

  /* bin grid over the local bounding box for point location */
  double grid_lo[3], grid_h[3];
  int grid_n[3];
  int *bin_ptr, *bin_elem;

  /* current node coordinates: Coor + mesh displacement (ALE), refreshed every step */
  int ale;           /* mesh displacement unknowns are present            */
  double *xc[DIM];   /* [num_nodes]                                       */

  /* DEM walls built from side sets ("DEM Wall Side Sets") */
  int walls_on;
  int nw;              /* wall nodes, global, sorted by global node id    */
  int *wall_gid;       /* [nw] global node id                             */
  int *wall_owner_loc; /* [nw] local node if owned on this rank, else -1  */
  int nseg;            /* wall segments (2D mesh)                         */
  int *seg;            /* [2*nseg] wall node indices                      */
  double *wall_x;      /* [3*nw] wall node positions at the last update   */
  double *wall_v;      /* [3*nw] fluid velocity at the wall nodes         */
  int npt_per_node;    /* LAMMPS points per wall node (2 for a z slab)    */
  int *wall_pt;        /* [npt_per_node*nw] LAMMPS point index            */
  double zlo, zhi;     /* slab extent for 2D mesh + 3D LAMMPS             */

  /* nodal arrays (local nodes) */
  int num_nodes;
  int *is_vertex;      /* 1 for element vertices                        */
  double *node_vol;    /* lumped vertex volume                          */
  double *node_eps;    /* fluid fraction                                */
  double *node_eps_old; /* fluid fraction before the last DEM interval  */
  double eps_dt;        /* length of that interval, 0 before the first  */
  double *node_f[DIM]; /* fluid reaction force per volume               */
  int eps_valid;

  /* particles (every particle known on every rank) */
  int np, np_cap;
  int *pid;
  double *px, *pv, *prad; /* 3*np, 3*np, np */
  int *pelem;             /* local element or -1                     */
  double *pxi;            /* 3*np parametric coordinates             */
  int *powner;            /* owning rank, Num_Proc if outside mesh    */
  double *beta;           /* np drag coefficient, F_d = beta (u - v)  */
  double *ufl;            /* 3*np fluid velocity at the particle     */
  double *fextra;         /* 3*np non-drag fluid force (pressure)    */
  double *drag_acc;       /* 3*np drag summed over DEM sub-steps     */
  int64_t run_start_step; /* LAMMPS step at the start of the run    */
  int id_max;
  int *id_to_index; /* [id_max+1] */
} cfd_dem_state;

static cfd_dem_state S;

static void lmp_check(const char *what) {
  if (lammps_has_error(S.lmp)) {
    char buf[1024];
    lammps_get_last_error_message(S.lmp, buf, sizeof(buf));
    GOMA_EH(GOMA_ERROR, "LAMMPS error during %s: %s", what, buf);
  }
}

static void lmp_cmd(const char *cmd) {
  lammps_command(S.lmp, cmd);
  lmp_check(cmd);
}

static int elem_shape(int ielem) { return type2shape(Elem_Type(S.exo, ielem)); }

static void elem_vertex_coords(int ielem, double coords[][3]) {
  const int nv = S.nverts[ielem];
  const int base = S.exo->elem_ptr[ielem];
  for (int i = 0; i < nv; i++) {
    const int node = S.exo->node_list[base + i];
    for (int k = 0; k < 3; k++)
      coords[i][k] = (k < S.dim) ? S.xc[k][node] : 0.0;
  }
}

/* Current coordinates of every local node; x must have up-to-date external values. */
static void update_node_coords(const double *x) {
  for (int k = 0; k < S.dim; k++) {
    for (int i = 0; i < S.num_nodes; i++) {
      double c = Coor[k][i];
      if (S.ale) {
        const int j = Index_Solution(i, MESH_DISPLACEMENT1 + k, 0, 0, -1, pg->imtrx);
        if (j >= 0)
          c += x[j];
      }
      S.xc[k][i] = c;
    }
  }
}

/* ------------------------------------------------------------------------- */
/* mesh setup                                                                */
/* ------------------------------------------------------------------------- */

/* Element topology and nodal storage; geometry is filled by update_mesh_geometry(). */
static void setup_mesh(void) {
  Exo_DB *exo = S.exo;
  const int ne = exo->num_elems;
  int e, i, k;

  S.num_elems = ne;
  S.num_nodes = exo->num_nodes;
  S.shape = calloc(ne, sizeof(int));
  S.nverts = calloc(ne, sizeof(int));
  S.bbox = calloc(ne, sizeof(*S.bbox));
  S.hi_ptr = calloc(ne + 1, sizeof(int));
  S.is_vertex = calloc(S.num_nodes, sizeof(int));
  S.node_vol = calloc(S.num_nodes, sizeof(double));
  S.node_eps = calloc(S.num_nodes, sizeof(double));
  S.node_eps_old = calloc(S.num_nodes, sizeof(double));
  for (k = 0; k < DIM; k++) {
    S.node_f[k] = calloc(S.num_nodes, sizeof(double));
    S.xc[k] = calloc(S.num_nodes, sizeof(double));
  }

  int n_hi = 0;
  for (e = 0; e < ne; e++) {
    S.shape[e] = elem_shape(e);
    S.nverts[e] = cfd_dem_num_vertices(S.shape[e]);
    if (S.nverts[e] < 0 || cfd_dem_shape_dim(S.shape[e]) != S.dim) {
      GOMA_EH(GOMA_ERROR,
              "CFD-DEM coupling supports only tri/quad (2D) and tet/hex (3D) bulk elements");
    }
    const int nn = elem_info(NNODES, Elem_Type(exo, e));
    n_hi += nn - S.nverts[e];
    const int base = exo->elem_ptr[e];
    for (i = 0; i < S.nverts[e]; i++)
      S.is_vertex[exo->node_list[base + i]] = 1;
  }

  S.hi_node = calloc(n_hi > 0 ? n_hi : 1, sizeof(int));
  S.hi_wt = calloc((n_hi > 0 ? n_hi : 1) * CFD_DEM_MAX_VERTS, sizeof(double));
  int pos = 0;
  for (e = 0; e < ne; e++) {
    S.hi_ptr[e] = pos;
    const int nn = elem_info(NNODES, Elem_Type(exo, e));
    const int base = exo->elem_ptr[e];
    for (i = S.nverts[e]; i < nn; i++)
      S.hi_node[pos++] = exo->node_list[base + i];
  }
  S.hi_ptr[ne] = pos;
}

/*
 * Geometry on the current (possibly moving) mesh: bounding boxes, lumped vertex volumes,
 * higher-order node weights and the point location bins. Called at init and before every
 * DEM interval, after update_node_coords().
 */
static void update_mesh_geometry(void) {
  Exo_DB *exo = S.exo;
  const int ne = S.num_elems;
  int e, i, k;

  memset(S.node_vol, 0, S.num_nodes * sizeof(double));
  for (e = 0; e < ne; e++) {
    double coords[CFD_DEM_MAX_VERTS][3], vol[CFD_DEM_MAX_VERTS];
    elem_vertex_coords(e, coords);
    for (k = 0; k < 3; k++) {
      S.bbox[e][k] = 1e300;
      S.bbox[e][3 + k] = -1e300;
    }
    for (i = 0; i < S.nverts[e]; i++)
      for (k = 0; k < 3; k++) {
        S.bbox[e][k] = fmin(S.bbox[e][k], coords[i][k]);
        S.bbox[e][3 + k] = fmax(S.bbox[e][3 + k], coords[i][k]);
      }
    cfd_dem_vertex_volumes(S.shape[e], coords, vol);
    const int base = exo->elem_ptr[e];
    for (i = 0; i < S.nverts[e]; i++)
      S.node_vol[exo->node_list[base + i]] += vol[i] * S.depth;
  }

  /* interpolation weights of higher-order nodes from the vertices */
  for (e = 0; e < ne; e++) {
    double coords[CFD_DEM_MAX_VERTS][3];
    elem_vertex_coords(e, coords);
    for (int j = S.hi_ptr[e]; j < S.hi_ptr[e + 1]; j++) {
      const int node = S.hi_node[j];
      double xn[3] = {0, 0, 0}, xi[3], N[CFD_DEM_MAX_VERTS];
      for (k = 0; k < S.dim; k++)
        xn[k] = S.xc[k][node];
      cfd_dem_shape_center(S.shape[e], xi);
      if (cfd_dem_invert_map(S.shape[e], coords, xn, xi) != 0) {
        GOMA_EH(GOMA_ERROR, "CFD-DEM: could not invert vertex map for node %d of element %d",
                node, e);
      }
      cfd_dem_vertex_shape(S.shape[e], xi, N, NULL);
      for (int v = 0; v < CFD_DEM_MAX_VERTS; v++)
        S.hi_wt[j * CFD_DEM_MAX_VERTS + v] = (v < S.nverts[e]) ? N[v] : 0.0;
    }
  }

  /* bin grid: about one element per bin */
  free(S.bin_ptr);
  free(S.bin_elem);
  double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
  for (e = 0; e < ne; e++)
    for (k = 0; k < 3; k++) {
      lo[k] = fmin(lo[k], S.bbox[e][k]);
      hi[k] = fmax(hi[k], S.bbox[e][3 + k]);
    }
  const double nb_target = fmax(1.0, (double)ne);
  double span[3], vol = 1.0;
  for (k = 0; k < S.dim; k++) {
    span[k] = fmax(hi[k] - lo[k], 1e-300);
    vol *= span[k];
  }
  const double h = pow(vol / nb_target, 1.0 / S.dim);
  for (k = 0; k < 3; k++) {
    if (k < S.dim && ne > 0) {
      S.grid_n[k] = (int)fmax(1.0, fmin(512.0, ceil(span[k] / h)));
      S.grid_lo[k] = lo[k];
      S.grid_h[k] = span[k] / S.grid_n[k];
    } else {
      S.grid_n[k] = 1;
      S.grid_lo[k] = 0.0;
      S.grid_h[k] = 1.0;
    }
  }
  const int nbins = S.grid_n[0] * S.grid_n[1] * S.grid_n[2];
  S.bin_ptr = calloc(nbins + 1, sizeof(int));
  int pass;
  for (pass = 0; pass < 2; pass++) {
    int *fill = (pass == 1) ? calloc(nbins, sizeof(int)) : NULL;
    for (e = 0; e < ne; e++) {
      int b0[3], b1[3];
      for (k = 0; k < 3; k++) {
        if (k < S.dim) {
          b0[k] = (int)floor((S.bbox[e][k] - S.grid_lo[k]) / S.grid_h[k]);
          b1[k] = (int)floor((S.bbox[e][3 + k] - S.grid_lo[k]) / S.grid_h[k]);
          b0[k] = MAX(0, MIN(S.grid_n[k] - 1, b0[k]));
          b1[k] = MAX(0, MIN(S.grid_n[k] - 1, b1[k]));
        } else {
          b0[k] = b1[k] = 0;
        }
      }
      for (int a = b0[0]; a <= b1[0]; a++)
        for (int b = b0[1]; b <= b1[1]; b++)
          for (int c = b0[2]; c <= b1[2]; c++) {
            const int bin = (c * S.grid_n[1] + b) * S.grid_n[0] + a;
            if (pass == 0)
              S.bin_ptr[bin + 1]++;
            else
              S.bin_elem[S.bin_ptr[bin] + fill[bin]++] = e;
          }
    }
    if (pass == 0) {
      for (int b = 0; b < nbins; b++)
        S.bin_ptr[b + 1] += S.bin_ptr[b];
      S.bin_elem = calloc(S.bin_ptr[nbins] > 0 ? S.bin_ptr[nbins] : 1, sizeof(int));
    } else {
      free(fill);
    }
  }
}

/* Locate x in the local mesh; returns local element (or -1) and xi. */
static int locate_point(const double x[3], double xi[3]) {
  int b[3], k;
  for (k = 0; k < 3; k++) {
    if (k < S.dim) {
      b[k] = (int)floor((x[k] - S.grid_lo[k]) / S.grid_h[k]);
      if (b[k] < 0 || b[k] >= S.grid_n[k])
        return -1;
    } else {
      b[k] = 0;
    }
  }
  const int bin = (b[2] * S.grid_n[1] + b[1]) * S.grid_n[0] + b[0];
  const double tol = 1.0e-10;
  for (int j = S.bin_ptr[bin]; j < S.bin_ptr[bin + 1]; j++) {
    const int e = S.bin_elem[j];
    int inbox = 1;
    for (k = 0; k < S.dim; k++) {
      const double pad = tol * (S.bbox[e][3 + k] - S.bbox[e][k]);
      if (x[k] < S.bbox[e][k] - pad || x[k] > S.bbox[e][3 + k] + pad)
        inbox = 0;
    }
    if (!inbox)
      continue;
    double coords[CFD_DEM_MAX_VERTS][3];
    elem_vertex_coords(e, coords);
    cfd_dem_shape_center(S.shape[e], xi);
    if (cfd_dem_invert_map(S.shape[e], coords, x, xi) == 0 &&
        cfd_dem_xi_inside(S.shape[e], xi, 1.0e-8)) {
      return e;
    }
  }
  return -1;
}

/* ------------------------------------------------------------------------- */
/* particles                                                                 */
/* ------------------------------------------------------------------------- */

static void ensure_particle_capacity(int np) {
  if (np <= S.np_cap)
    return;
  S.np_cap = MAX(np, 2 * S.np_cap);
  S.pid = realloc(S.pid, S.np_cap * sizeof(int));
  S.px = realloc(S.px, 3 * S.np_cap * sizeof(double));
  S.pv = realloc(S.pv, 3 * S.np_cap * sizeof(double));
  S.prad = realloc(S.prad, S.np_cap * sizeof(double));
  S.pelem = realloc(S.pelem, S.np_cap * sizeof(int));
  S.pxi = realloc(S.pxi, 3 * S.np_cap * sizeof(double));
  S.powner = realloc(S.powner, S.np_cap * sizeof(int));
  S.beta = realloc(S.beta, S.np_cap * sizeof(double));
  S.ufl = realloc(S.ufl, 3 * S.np_cap * sizeof(double));
  S.fextra = realloc(S.fextra, 3 * S.np_cap * sizeof(double));
  S.drag_acc = realloc(S.drag_acc, 3 * S.np_cap * sizeof(double));
}

static double particle_volume(int p) {
  const double r = S.prad[p];
  return (S.lmp_dim == 3) ? (4.0 / 3.0) * M_PI * r * r * r : M_PI * r * r;
}

static void locate_particles(void);

/* Gather all particles everywhere, locate them, and decide owners. */
static void gather_particles(void) {
  const double natoms = lammps_get_natoms(S.lmp);
  if (natoms > 2.0e9)
    GOMA_EH(GOMA_ERROR, "CFD-DEM: too many particles for the gather-all coupler");
  S.np = (int)natoms;
  ensure_particle_capacity(MAX(S.np, 1));

  if (S.np > 0) {
    lammps_gather_concat(S.lmp, "id", 0, 1, S.pid);
    lammps_gather_concat(S.lmp, "x", 1, 3, S.px);
    lammps_gather_concat(S.lmp, "v", 1, 3, S.pv);
    lammps_gather_concat(S.lmp, "radius", 1, 1, S.prad);
    lmp_check("gather particles (atom_style sphere is required)");
  }

  /* id -> index map, needed to fill fix external on each rank's local atoms */
  int id_max = 0;
  for (int p = 0; p < S.np; p++)
    id_max = MAX(id_max, S.pid[p]);
  if (id_max > S.id_max || S.id_to_index == NULL) {
    S.id_max = id_max;
    S.id_to_index = realloc(S.id_to_index, (id_max + 1) * sizeof(int));
  }
  for (int i = 0; i <= S.id_max; i++)
    S.id_to_index[i] = -1;
  for (int p = 0; p < S.np; p++)
    S.id_to_index[S.pid[p]] = p;

  locate_particles();
}

/* Locate every particle in the current mesh and decide its owner. */
static void locate_particles(void) {
  for (int p = 0; p < S.np; p++) {
    double xp[3] = {S.px[3 * p], S.px[3 * p + 1], S.dim == 3 ? S.px[3 * p + 2] : 0.0};
    S.pelem[p] = locate_point(xp, &S.pxi[3 * p]);
    S.powner[p] = (S.pelem[p] >= 0 && S.dpi->elem_owner[S.pelem[p]] == ProcID) ? ProcID : Num_Proc;
  }
  if (S.np > 0)
    MPI_Allreduce(MPI_IN_PLACE, S.powner, S.np, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

  int outside = 0;
  for (int p = 0; p < S.np; p++)
    if (S.powner[p] == Num_Proc)
      outside++;
  if (outside > 0)
    P0PRINTF("CFD-DEM: %d of %d particles lie outside the fluid mesh (no coupling)\n", outside,
             S.np);
}

/* ------------------------------------------------------------------------- */
/* deposition: particle quantities -> nodal fields                           */
/* ------------------------------------------------------------------------- */

/* Push owned vertex values to external nodes, then fill higher-order nodes. */
static void finish_nodal_field(double *f) {
  exchange_node(cx[0], S.dpi, f);
  for (int e = 0; e < S.num_elems; e++) {
    const int base = S.exo->elem_ptr[e];
    for (int j = S.hi_ptr[e]; j < S.hi_ptr[e + 1]; j++) {
      double val = 0.0;
      for (int v = 0; v < S.nverts[e]; v++)
        val += S.hi_wt[j * CFD_DEM_MAX_VERTS + v] * f[S.exo->node_list[base + v]];
      f[S.hi_node[j]] = val;
    }
  }
}

static void compute_void_fraction(void) {
  double *solid = calloc(S.num_nodes, sizeof(double));
  for (int p = 0; p < S.np; p++) {
    const int e = S.pelem[p];
    if (e < 0)
      continue;
    double N[CFD_DEM_MAX_VERTS];
    cfd_dem_vertex_shape(S.shape[e], &S.pxi[3 * p], N, NULL);
    const double Vp = particle_volume(p);
    const int base = S.exo->elem_ptr[e];
    for (int v = 0; v < S.nverts[e]; v++)
      solid[S.exo->node_list[base + v]] += Vp * N[v];
  }
  int clipped = 0;
  for (int i = 0; i < S.num_nodes; i++) {
    S.node_eps[i] = 1.0;
    if (S.is_vertex[i] && S.node_vol[i] > 0.0) {
      double eps = 1.0 - solid[i] / S.node_vol[i];
      if (eps < cfd_dem->eps_min) {
        if (i < S.dpi->num_owned_nodes)
          clipped++;
        eps = cfd_dem->eps_min;
      }
      S.node_eps[i] = eps;
    }
  }
  free(solid);
  finish_nodal_field(S.node_eps);
  S.eps_valid = TRUE;

  MPI_Allreduce(MPI_IN_PLACE, &clipped, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (clipped > 0)
    P0PRINTF("CFD-DEM: void fraction clipped to %g at %d nodes\n", cfd_dem->eps_min, clipped);
}

/* Fluid reaction force per unit volume: -sum_p w_i F_fluid,p / V_i */
static void compute_reaction_field(const double *fluid_force) {
  for (int k = 0; k < DIM; k++)
    memset(S.node_f[k], 0, S.num_nodes * sizeof(double));
  if (cfd_dem->coupling_mode == CFD_DEM_COUPLE_TWO_WAY) {
    for (int p = 0; p < S.np; p++) {
      const int e = S.pelem[p];
      if (e < 0)
        continue;
      double N[CFD_DEM_MAX_VERTS];
      cfd_dem_vertex_shape(S.shape[e], &S.pxi[3 * p], N, NULL);
      const int base = S.exo->elem_ptr[e];
      for (int v = 0; v < S.nverts[e]; v++)
        for (int k = 0; k < S.dim; k++)
          S.node_f[k][S.exo->node_list[base + v]] -= N[v] * fluid_force[3 * p + k];
    }
    for (int i = 0; i < S.num_nodes; i++)
      for (int k = 0; k < S.dim; k++)
        S.node_f[k][i] = (S.is_vertex[i] && S.node_vol[i] > 0.0) ? S.node_f[k][i] / S.node_vol[i]
                                                                  : 0.0;
  }
  for (int k = 0; k < S.dim; k++) {
    finish_nodal_field(S.node_f[k]);
    const int w = cfd_dem->drag_field_index[k];
    if (w >= 0)
      memcpy(efv->ext_fld_ndl_val[w], S.node_f[k], S.num_nodes * sizeof(double));
  }

  /* conservation diagnostic: total reaction on fluid vs. total fluid-side particle force */
  double sums[2 * DIM] = {0};
  for (int p = 0; p < S.np; p++)
    if (S.powner[p] == ProcID)
      for (int k = 0; k < S.dim; k++)
        sums[k] += fluid_force[3 * p + k];
  for (int i = 0; i < S.dpi->num_owned_nodes; i++)
    for (int k = 0; k < S.dim; k++)
      sums[DIM + k] += S.node_f[k][i] * S.node_vol[i];
  MPI_Allreduce(MPI_IN_PLACE, sums, 2 * DIM, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  if (cfd_dem->coupling_mode == CFD_DEM_COUPLE_TWO_WAY) {
    P0PRINTF("CFD-DEM: drag on particles = (%g, %g, %g), reaction on fluid = (%g, %g, %g)\n",
             sums[0], sums[1], S.dim == 3 ? sums[2] : 0.0, sums[DIM], sums[DIM + 1],
             S.dim == 3 ? sums[DIM + 2] : 0.0);
  }
}

/* ------------------------------------------------------------------------- */
/* drag                                                                      */
/* ------------------------------------------------------------------------- */

/* Load Goma field variables in element e at parametric xi using solution x. */
static void load_fields_at(
    int e, const double xi[3], double *x, double *x_old, double *xdot, double *xdot_old) {
  int err = load_elem_dofptr(e, S.exo, x, x_old, xdot, xdot_old, 0);
  GOMA_EH(err, "load_elem_dofptr");
  err = bf_mp_init(pd);
  GOMA_EH(err, "bf_mp_init");
  double xi_local[DIM] = {xi[0], xi[1], xi[2]};
  err = load_basis_functions(xi_local, bfd);
  GOMA_EH(err, "load_basis_functions");
  err = beer_belly();
  GOMA_EH(err, "beer_belly");
  err = load_fv();
  GOMA_EH(err, "load_fv");
  err = load_bf_grad();
  GOMA_EH(err, "load_bf_grad");
  err = load_fv_grads();
  GOMA_EH(err, "load_fv_grads");
}

/*
 * Particle-fluid coupling coefficients, frozen over one goma step.
 *
 * For each owned particle the converged fluid at t^{n+1} is sampled at the particle and
 * the drag is linearized as F_d = beta (u_f - v).  The LAMMPS callback then applies
 *     F_p = c_d beta (u_f - v(t)) + F_extra
 * on every DEM sub-step with the particle's *current* velocity, so particles relax on the
 * DEM time scale even when the goma step is much longer than the particle response time.
 *
 * Force partition follows Zhou, Kuang, Chu & Yu (2010), J. Fluid Mech. 661, 482-510:
 *   Model A (div(eps T) in the fluid): c_d = 1, F_extra = -V_p grad p, and the fluid reaction
 *            is the drag only (the pressure part is carried by the eps grad p term).
 *   Model B (div(T) in the fluid):     c_d = 1/eps, F_extra = 0, fluid reaction is the same.
 * Viscous-stress, lift and virtual-mass forces are not included.
 */
static void compute_coupling_coefficients(
    double *x, double *x_old, double *xdot, double *xdot_old, double time) {
  memset(S.beta, 0, S.np * sizeof(double));
  memset(S.ufl, 0, 3 * S.np * sizeof(double));
  memset(S.fextra, 0, 3 * S.np * sizeof(double));
  if (cfd_dem->coupling_mode == CFD_DEM_COUPLE_VOID_FRACTION)
    return;

  for (int p = 0; p < S.np; p++) {
    if (S.powner[p] != ProcID)
      continue;
    load_fields_at(S.pelem[p], &S.pxi[3 * p], x, x_old, xdot, xdot_old);

    const double rho = density(NULL, time);
    double gamma_dot[DIM][DIM];
    for (int a = 0; a < DIM; a++)
      for (int b = 0; b < DIM; b++)
        gamma_dot[a][b] = fv->grad_v[a][b] + fv->grad_v[b][a];
    const double mu = viscosity(gn, gamma_dot, NULL);
    const double eps = pd->v[pg->imtrx][VOID_FRACTION] ? fv->void_fraction : 1.0;

    double umag = 0.0;
    for (int k = 0; k < S.dim; k++) {
      S.ufl[3 * p + k] = fv->v[k];
      umag += (fv->v[k] - S.pv[3 * p + k]) * (fv->v[k] - S.pv[3 * p + k]);
    }
    umag = sqrt(umag);
    double beta =
        cfd_dem_drag_coefficient(cfd_dem->drag_model, rho, mu, eps, 2.0 * S.prad[p], umag);
    if (beta < 0.0)
      GOMA_EH(GOMA_ERROR, "unknown CFD-DEM drag model");

    if (upd->vans_model == 2) {
      beta /= eps;
    } else {
      const double Vp = particle_volume(p);
      for (int k = 0; k < S.dim; k++)
        S.fextra[3 * p + k] = -Vp * fv->grad_P[k];
    }
    S.beta[p] = beta;
  }
  if (S.np > 0) {
    MPI_Allreduce(MPI_IN_PLACE, S.beta, S.np, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, S.ufl, 3 * S.np, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, S.fextra, 3 * S.np, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  }
  if (getenv("CFD_DEM_DEBUG") != NULL) {
    for (int p = 0; p < MIN(S.np, 4); p++) {
      if (S.powner[p] == ProcID) {
        fprintf(stdout,
                "CFD-DEM debug [rank %d] p=%d id=%d elem=%d xi=(%g,%g) x=(%g,%g) v=(%g,%g) "
                "beta=%g ufl=(%g,%g) fextra=(%g,%g)\n",
                ProcID, p, S.pid[p], S.pelem[p], S.pxi[3 * p], S.pxi[3 * p + 1], S.px[3 * p],
                S.px[3 * p + 1], S.pv[3 * p], S.pv[3 * p + 1], S.beta[p], S.ufl[3 * p],
                S.ufl[3 * p + 1], S.fextra[3 * p], S.fextra[3 * p + 1]);
        fflush(stdout);
      }
    }
  }
}

/*
 * fix external pf/callback: called by LAMMPS every DEM step (post_force) for local atoms.
 * Also accumulates the drag actually applied, so the fluid receives the time-averaged
 * reaction (exact momentum exchange over the coupling interval).
 */
static void fix_external_callback(
    void *ptr, int64_t timestep, int nlocal, int *ids, double **xatom, double **fexternal) {
  (void)ptr, (void)timestep, (void)xatom;
  double **v = (double **)lammps_extract_atom(S.lmp, "v");
  for (int i = 0; i < nlocal; i++) {
    const int id = ids[i];
    const int p = (id >= 0 && id <= S.id_max) ? S.id_to_index[id] : -1;
    fexternal[i][0] = fexternal[i][1] = fexternal[i][2] = 0.0;
    if (p < 0 || S.beta[p] == 0.0)
      continue;
    for (int k = 0; k < S.dim; k++) {
      const double fd = S.beta[p] * (S.ufl[3 * p + k] - v[i][k]);
      fexternal[i][k] = fd + S.fextra[3 * p + k];
      /* setup() also calls post_force; only accumulate the run's own steps */
      if (timestep > S.run_start_step)
        S.drag_acc[3 * p + k] += fd;
    }
  }
}

/* ------------------------------------------------------------------------- */
/* DEM walls from side sets                                                  */
/* ------------------------------------------------------------------------- */

static int cmp_int(const void *a, const void *b) {
  const int ia = *(const int *)a, ib = *(const int *)b;
  return (ia > ib) - (ia < ib);
}

static int wall_index(int gid) {
  const int *hit = bsearch(&gid, S.wall_gid, S.nw, sizeof(int), cmp_int);
  return hit ? (int)(hit - S.wall_gid) : -1;
}

/* Wall node positions (current mesh) and fluid velocities, summed from the owning ranks. */
static void wall_node_state(const double *x, double *pos, double *vel) {
  memset(pos, 0, 3 * S.nw * sizeof(double));
  memset(vel, 0, 3 * S.nw * sizeof(double));
  for (int w = 0; w < S.nw; w++) {
    const int i = S.wall_owner_loc[w];
    if (i < 0)
      continue;
    for (int k = 0; k < S.dim; k++) {
      pos[3 * w + k] = S.xc[k][i];
      const int j = Index_Solution(i, VELOCITY1 + k, 0, 0, -1, pg->imtrx);
      if (j >= 0)
        vel[3 * w + k] = x[j];
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, pos, 3 * S.nw, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, vel, 3 * S.nw, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}

static void *wall_extract(const char *name) {
  int dim = 0;
  void *ptr = cfd_dem_lammps_fix_extract(S.lmp, CFD_DEM_WALL_FIX_ID, name, &dim);
  if (ptr == NULL)
    GOMA_EH(GOMA_ERROR,
            "CFD-DEM: fix %s does not provide \"%s\"; LAMMPS needs fix surface/global with "
            "the \"external\" move style",
            CFD_DEM_WALL_FIX_ID, name);
  return ptr;
}

static double wall_layer_z(int l) { return (S.npt_per_node == 2) ? (l ? S.zhi : S.zlo) : 0.0; }

/*
 * Build DEM walls from the "DEM Wall Side Sets": every side of a listed side set becomes one
 * (linear side) or two (quadratic side, through the midside node) segments. For a 2D mesh with
 * 3D LAMMPS each segment is extruded over the LAMMPS z extent as two triangles. The surfaces
 * are written to a molecule file, read by a fix surface/global, and moved with
 * "fix_modify move ... external": every DEM interval the points travel linearly from the mesh
 * position at t^n to t^{n+1} and present the fluid velocity at the wall nodes as their contact
 * velocity (the wall material velocity for no-slip walls, which need not equal the mesh
 * velocity of nodes sliding along a wall).
 */
static void setup_walls(const double *x) {
  if (cfd_dem->num_wall_ss <= 0)
    return;
  if (S.dim != 2)
    GOMA_EH(GOMA_ERROR, "CFD-DEM: DEM Wall Side Sets is implemented for 2D meshes only");
  Exo_DB *exo = S.exo;

  for (int i = 0; i < cfd_dem->num_wall_ss; i++) {
    int found = 0;
    for (int j = 0; j < S.dpi->num_side_sets_global; j++)
      if (S.dpi->ss_id_global[j] == cfd_dem->wall_ss_ids[i])
        found = 1;
    if (!found)
      GOMA_EH(GOMA_ERROR, "CFD-DEM: DEM Wall Side Sets: side set %d is not in the mesh",
              cfd_dem->wall_ss_ids[i]);
  }

  /* local segments (global node id pairs) from sides of owned elements */
  int nloc = 0, cap = 64;
  int *lseg = malloc(2 * cap * sizeof(int));
  for (int iss = 0; iss < exo->num_side_sets; iss++) {
    int listed = 0;
    for (int i = 0; i < cfd_dem->num_wall_ss; i++)
      if (exo->ss_id[iss] == cfd_dem->wall_ss_ids[i])
        listed = 1;
    if (!listed)
      continue;
    for (int j = 0; j < exo->ss_num_sides[iss]; j++) {
      const int e = exo->ss_elem_list[exo->ss_elem_index[iss] + j];
      if (S.dpi->elem_owner[e] != ProcID)
        continue;
      const int base = exo->elem_ptr[e];
      const int nn = elem_info(NNODES, Elem_Type(exo, e));
      int verts[2], nvs = 0, mid = -1;
      for (int k = exo->ss_node_side_index[iss][j]; k < exo->ss_node_side_index[iss][j + 1];
           k++) {
        const int node = exo->ss_node_list[iss][k];
        int q;
        for (q = 0; q < nn; q++)
          if (exo->node_list[base + q] == node)
            break;
        if (q < S.nverts[e]) {
          if (nvs < 2)
            verts[nvs] = node;
          nvs++;
        } else if (q < nn) {
          mid = node;
        }
      }
      if (nvs != 2)
        GOMA_EH(GOMA_ERROR, "CFD-DEM: side %d of side set %d does not have two vertices", j,
                exo->ss_id[iss]);
      int chain[3] = {verts[0], mid, verts[1]};
      const int nc = (mid >= 0) ? 3 : 2;
      if (mid < 0)
        chain[1] = verts[1];
      for (int c = 0; c + 1 < nc; c++) {
        if (nloc == cap) {
          cap *= 2;
          lseg = realloc(lseg, 2 * cap * sizeof(int));
        }
        lseg[2 * nloc] = S.dpi->node_index_global[chain[c]];
        lseg[2 * nloc + 1] = S.dpi->node_index_global[chain[c + 1]];
        nloc++;
      }
    }
  }

  /* all segments on every rank */
  int *counts = malloc(Num_Proc * sizeof(int)), *displs = malloc(Num_Proc * sizeof(int));
  int nint = 2 * nloc;
  MPI_Allgather(&nint, 1, MPI_INT, counts, 1, MPI_INT, MPI_COMM_WORLD);
  int total = 0;
  for (int r = 0; r < Num_Proc; r++) {
    displs[r] = total;
    total += counts[r];
  }
  int *gseg = malloc(MAX(total, 1) * sizeof(int));
  MPI_Allgatherv(lseg, nint, MPI_INT, gseg, counts, displs, MPI_INT, MPI_COMM_WORLD);
  free(lseg);
  free(counts);
  free(displs);
  S.nseg = total / 2;
  if (S.nseg == 0)
    GOMA_EH(GOMA_ERROR, "CFD-DEM: DEM Wall Side Sets contain no sides");

  /* unique wall nodes, segments as wall node indices */
  int *ids = malloc(total * sizeof(int));
  memcpy(ids, gseg, total * sizeof(int));
  qsort(ids, total, sizeof(int), cmp_int);
  int nu = 0;
  for (int i = 0; i < total; i++)
    if (nu == 0 || ids[i] != ids[nu - 1])
      ids[nu++] = ids[i];
  S.nw = nu;
  S.wall_gid = realloc(ids, nu * sizeof(int));
  S.seg = malloc(total * sizeof(int));
  for (int i = 0; i < total; i++)
    S.seg[i] = wall_index(gseg[i]);
  free(gseg);

  S.wall_owner_loc = malloc(S.nw * sizeof(int));
  for (int w = 0; w < S.nw; w++)
    S.wall_owner_loc[w] = -1;
  for (int i = 0; i < S.dpi->num_owned_nodes; i++) {
    const int w = wall_index(S.dpi->node_index_global[i]);
    if (w >= 0)
      S.wall_owner_loc[w] = i;
  }
  {
    int *have = calloc(S.nw, sizeof(int));
    for (int w = 0; w < S.nw; w++)
      have[w] = (S.wall_owner_loc[w] >= 0);
    MPI_Allreduce(MPI_IN_PLACE, have, S.nw, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    for (int w = 0; w < S.nw; w++)
      if (have[w] != 1)
        GOMA_EH(GOMA_ERROR, "CFD-DEM: wall node %d has %d owners", S.wall_gid[w] + 1, have[w]);
    free(have);
  }

  S.wall_x = calloc(3 * S.nw, sizeof(double));
  S.wall_v = calloc(3 * S.nw, sizeof(double));
  wall_node_state(x, S.wall_x, S.wall_v);

  /* LAMMPS geometry: lines (2D LAMMPS) or a z slab of triangles (3D LAMMPS) */
  S.npt_per_node = (S.lmp_dim == 3) ? 2 : 1;
  if (S.lmp_dim == 3) {
    const double *boxlo = (const double *)lammps_extract_global(S.lmp, "boxlo");
    const double *boxhi = (const double *)lammps_extract_global(S.lmp, "boxhi");
    S.zlo = boxlo[2];
    S.zhi = boxhi[2];
    if (fabs((S.zhi - S.zlo) - S.depth) > 1.0e-10 * fmax(1.0, S.depth))
      GOMA_WH(GOMA_ERROR,
              "CFD-DEM: LAMMPS box z extent %g differs from DEM 2D Depth %g; walls span the box",
              S.zhi - S.zlo, S.depth);
  }

  if (ProcID == 0) {
    FILE *fp = fopen(CFD_DEM_WALL_FILE, "w");
    if (fp == NULL)
      GOMA_EH(GOMA_ERROR, "CFD-DEM: cannot write %s", CFD_DEM_WALL_FILE);
    fprintf(fp, "LAMMPS molecule file: Goma DEM walls from side sets");
    for (int i = 0; i < cfd_dem->num_wall_ss; i++)
      fprintf(fp, " %d", cfd_dem->wall_ss_ids[i]);
    fprintf(fp, " (written by goma, do not edit)\n\n");
    if (S.lmp_dim == 3) {
      fprintf(fp, "%d triangles\n\nTriangles\n\n", 2 * S.nseg);
      for (int sgi = 0; sgi < S.nseg; sgi++) {
        const double *a = &S.wall_x[3 * S.seg[2 * sgi]], *b = &S.wall_x[3 * S.seg[2 * sgi + 1]];
        fprintf(fp, "%d 1 1 %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", 2 * sgi + 1,
                a[0], a[1], S.zlo, b[0], b[1], S.zlo, b[0], b[1], S.zhi);
        fprintf(fp, "%d 1 1 %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", 2 * sgi + 2,
                a[0], a[1], S.zlo, b[0], b[1], S.zhi, a[0], a[1], S.zhi);
      }
    } else {
      fprintf(fp, "%d lines\n\nLines\n\n", S.nseg);
      for (int sgi = 0; sgi < S.nseg; sgi++) {
        const double *a = &S.wall_x[3 * S.seg[2 * sgi]], *b = &S.wall_x[3 * S.seg[2 * sgi + 1]];
        fprintf(fp, "%d 1 1 %.17g %.17g %.17g %.17g\n", sgi + 1, a[0], a[1], b[0], b[1]);
      }
    }
    fclose(fp);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  char cmd[CFD_DEM_WALL_ARG_LEN + 256];
  snprintf(cmd, sizeof(cmd), "molecule %s %s", CFD_DEM_WALL_MOL_ID, CFD_DEM_WALL_FILE);
  lmp_cmd(cmd);
  snprintf(cmd, sizeof(cmd), "fix %s all surface/global input mol %s %s", CFD_DEM_WALL_FIX_ID,
           CFD_DEM_WALL_MOL_ID, cfd_dem->wall_args);
  lmp_cmd(cmd);
  snprintf(cmd, sizeof(cmd), "fix_modify %s move 1 external", CFD_DEM_WALL_FIX_ID);
  lmp_cmd(cmd);

  /* LAMMPS point index of each wall node (points are unique by exact coordinates) */
  const int npoints = *(int *)wall_extract("npoints");
  const double *pts = (const double *)wall_extract("points");
  S.wall_pt = malloc(S.npt_per_node * S.nw * sizeof(int));
  for (int w = 0; w < S.nw; w++)
    for (int l = 0; l < S.npt_per_node; l++) {
      const double xw[3] = {S.wall_x[3 * w], S.wall_x[3 * w + 1], wall_layer_z(l)};
      int hit = -1;
      for (int p = 0; p < npoints && hit < 0; p++)
        if (pts[3 * p] == xw[0] && pts[3 * p + 1] == xw[1] && pts[3 * p + 2] == xw[2])
          hit = p;
      if (hit < 0)
        GOMA_EH(GOMA_ERROR, "CFD-DEM: wall node %d not found among the LAMMPS surface points",
                S.wall_gid[w] + 1);
      S.wall_pt[S.npt_per_node * w + l] = hit;
    }
  if (npoints != S.npt_per_node * S.nw)
    GOMA_EH(GOMA_ERROR, "CFD-DEM: LAMMPS has %d surface points for %d wall nodes", npoints,
            S.nw);

  S.walls_on = TRUE;
  P0PRINTF("CFD-DEM: %d DEM wall segments (%d nodes) from %d side sets -> fix %s\n", S.nseg,
           S.nw, cfd_dem->num_wall_ss, CFD_DEM_WALL_FIX_ID);
}

/* Move the walls from their last position (t0) to the current mesh (t1) over the next run. */
static void set_wall_motion(const double *x, double t0, double t1) {
  if (!S.walls_on)
    return;
  double *pos = malloc(3 * S.nw * sizeof(double));
  double *vel = malloc(3 * S.nw * sizeof(double));
  wall_node_state(x, pos, vel);
  double **x0 = (double **)wall_extract("external/x0");
  double **x1 = (double **)wall_extract("external/x1");
  double **v = (double **)wall_extract("external/v");
  double *tw = (double *)wall_extract("external/time");
  for (int w = 0; w < S.nw; w++)
    for (int l = 0; l < S.npt_per_node; l++) {
      const int p = S.wall_pt[S.npt_per_node * w + l];
      const double z = wall_layer_z(l);
      for (int k = 0; k < 3; k++) {
        x0[p][k] = (k < 2) ? S.wall_x[3 * w + k] : z;
        x1[p][k] = (k < 2) ? pos[3 * w + k] : z;
        v[p][k] = (k < 2) ? vel[3 * w + k] : 0.0;
      }
    }
  tw[0] = t0;
  tw[1] = t1;
  memcpy(S.wall_x, pos, 3 * S.nw * sizeof(double));
  memcpy(S.wall_v, vel, 3 * S.nw * sizeof(double));
  free(pos);
  free(vel);
}

/* After a run the LAMMPS wall points must sit on the mesh at t^{n+1}; returns max error. */
static double wall_position_error(void) {
  if (!S.walls_on)
    return 0.0;
  const double *pts = (const double *)wall_extract("points");
  double err = 0.0;
  for (int w = 0; w < S.nw; w++)
    for (int l = 0; l < S.npt_per_node; l++) {
      const int p = S.wall_pt[S.npt_per_node * w + l];
      for (int k = 0; k < 2; k++)
        err = fmax(err, fabs(pts[3 * p + k] - S.wall_x[3 * w + k]));
    }
  return err;
}

/* ------------------------------------------------------------------------- */
/* public API                                                                */
/* ------------------------------------------------------------------------- */

int cfd_dem_init(Exo_DB *exo, Dpi *dpi, double *x, double time) {
  memset(&S, 0, sizeof(S));
  S.exo = exo;
  S.dpi = dpi;
  S.dim = exo->num_dim;
  S.first_run = TRUE;

  if (sizeof(int) != (size_t)lammps_extract_setting(NULL, "tagint"))
    GOMA_EH(GOMA_ERROR, "CFD-DEM coupling requires LAMMPS built with LAMMPS_SIZES=smallbig");

  char *argv[] = {"goma", "-log", "log.lammps", "-screen", "none", NULL};
  S.lmp = lammps_open(5, argv, MPI_COMM_WORLD, NULL);
  if (S.lmp == NULL)
    GOMA_EH(GOMA_ERROR, "CFD-DEM: lammps_open failed");
  lammps_file(S.lmp, cfd_dem->lammps_input);
  lmp_check(cfd_dem->lammps_input);

  S.lmp_dim = lammps_extract_setting(S.lmp, "dimension");
  if (S.dim == 3 && S.lmp_dim != 3)
    GOMA_EH(GOMA_ERROR, "CFD-DEM: a 3D goma mesh needs a 3D LAMMPS simulation");
  S.depth = 1.0;
  if (S.dim == 2 && S.lmp_dim == 3) {
    if (cfd_dem->depth_2d <= 0.0)
      GOMA_EH(GOMA_ERROR, "CFD-DEM: 2D mesh with 3D particles requires \"DEM 2D Depth\"");
    S.depth = cfd_dem->depth_2d;
  }
  if (lammps_extract_atom(S.lmp, "radius") == NULL && lammps_get_natoms(S.lmp) > 0)
    GOMA_EH(GOMA_ERROR, "CFD-DEM: LAMMPS must use atom_style sphere (per-atom radius)");

  /* the fix external that carries fluid forces is owned by the coupler */
  if (lammps_has_id(S.lmp, "fix", cfd_dem->fix_id)) {
    GOMA_EH(GOMA_ERROR,
            "CFD-DEM: fix %s already exists in %s; remove it, goma creates "
            "\"fix %s all external pf/callback 1 1\" itself",
            cfd_dem->fix_id, cfd_dem->lammps_input, cfd_dem->fix_id);
  }
  {
    char fcmd[256];
    snprintf(fcmd, sizeof(fcmd), "fix %s all external pf/callback 1 1", cfd_dem->fix_id);
    lmp_cmd(fcmd);
    /* note: LAMMPS silently ignores the call if the user pointer is NULL */
    lammps_set_fix_external_callback(S.lmp, cfd_dem->fix_id, fix_external_callback, &S);
    lmp_check("lammps_set_fix_external_callback");
  }

  /* synchronize clocks */
  char cmd[256];
  snprintf(cmd, sizeof(cmd), "reset_timestep 0 time %.17g", time);
  lmp_cmd(cmd);

  /* resolve drag field indices among the external fields */
  for (int k = 0; k < DIM; k++) {
    cfd_dem->drag_field_index[k] = -1;
    if (k >= S.dim)
      continue;
    for (int w = 0; w < efv->Num_external_field; w++)
      if (strcmp(efv->name[w], cfd_dem->drag_field_names[k]) == 0)
        cfd_dem->drag_field_index[k] = w;
    if (cfd_dem->coupling_mode == CFD_DEM_COUPLE_TWO_WAY && cfd_dem->drag_field_index[k] < 0) {
      GOMA_EH(GOMA_ERROR,
              "CFD-DEM two-way coupling needs \"External Field = %s Q1 CFD_DEM\" in the input",
              cfd_dem->drag_field_names[k]);
    }
    const int w = cfd_dem->drag_field_index[k];
    if (w >= 0 && efv->ext_fld_ndl_val[w] == NULL)
      efv->ext_fld_ndl_val[w] = calloc(exo->num_nodes, sizeof(double));
  }

  S.ale = Num_Var_In_Type[pg->imtrx][MESH_DISPLACEMENT1] > 0;
  setup_mesh();
  update_node_coords(x);
  update_mesh_geometry();
  setup_walls(x);
  gather_particles();
  compute_void_fraction();
  memcpy(S.node_eps_old, S.node_eps, S.num_nodes * sizeof(double));
  S.eps_dt = 0.0;
  {
    double *zero = calloc(3 * MAX(S.np, 1), sizeof(double));
    compute_reaction_field(zero);
    free(zero);
  }

  P0PRINTF("CFD-DEM: LAMMPS initialized from %s, %d particles, LAMMPS dimension %d\n",
           cfd_dem->lammps_input, S.np, S.lmp_dim);
  return 0;
}

/*
 * The void fraction is not integrated by goma: it is set from the particles once per accepted
 * step and held fixed (FIX'd dofs, which Newton leaves alone, xdot included). Its rate is the
 * change over the DEM interval that produced it,
 *     xdot = (eps^n - eps^{n-1}) / (t^n - t^{n-1}),
 * a backward difference independent of the goma step being tried and of the time integrator.
 * Deriving xdot from the integrator instead (e.g. 2 (eps - eps_old) / dt - xdot_old for the
 * trapezoid rule) treats the once-per-step jump in eps as happening within the current step:
 * the rate rings in sign forever under the trapezoid rule and grows as 1/dt when a step is
 * retried with a smaller dt, which can drive the time step control to collapse.
 */
int cfd_dem_apply_void_fraction(double *x, double *xdot) {
  if (!S.eps_valid)
    return -1;
  int written = 0;
  for (int i = 0; i < S.num_nodes; i++) {
    for (int mn = 0; mn < upd->Num_Mat; mn++) {
      const int j = Index_Solution(i, VOID_FRACTION, 0, 0, mn, pg->imtrx);
      if (j < 0)
        continue;
      x[j] = S.node_eps[i];
      xdot[j] = (S.eps_dt > 0.0) ? (S.node_eps[i] - S.node_eps_old[i]) / S.eps_dt : 0.0;
      written++;
    }
  }
  if (written == 0)
    GOMA_EH(GOMA_ERROR, "CFD-DEM: no VOID_FRACTION unknowns found (EQ = void_fraction ...)");
  return 0;
}

int cfd_dem_advance(double *x,
                    double *x_old,
                    double *xdot,
                    double *xdot_old,
                    double time_old,
                    double time_new,
                    Exo_DB *exo,
                    Dpi *dpi) {
  (void)exo;
  (void)dpi;
  const double dt = time_new - time_old;
  if (dt <= 0.0)
    return 0;

  /* 0. moving mesh: geometry at t^{n+1}, particles (still at t^n) located in it */
  if (S.ale) {
    update_node_coords(x);
    update_mesh_geometry();
    locate_particles();
  }

  /* 1. drag coefficients and fluid velocity at the particles from the fluid at t^{n+1} */
  compute_coupling_coefficients(x, x_old, xdot, xdot_old, time_new);

  /* walls follow the mesh from t^n to t^{n+1} during the run */
  set_wall_motion(x, time_old, time_new);
  memset(S.drag_acc, 0, 3 * S.np * sizeof(double));
  S.run_start_step = (int64_t)(*(int64_t *)lammps_extract_global(S.lmp, "ntimestep"));

  /* 2. advance LAMMPS from time_old to time_new */
  int nsub = 1;
  if (cfd_dem->dem_max_dt > 0.0)
    nsub = (int)ceil(dt / cfd_dem->dem_max_dt * (1.0 - 1.0e-12));
  nsub = MAX(nsub, 1);
  const double dem_dt = dt / nsub;
  char cmd[256];
  int pre = S.first_run;
  if (fabs(dem_dt - S.last_dt) > 1.0e-14 * dem_dt) {
    snprintf(cmd, sizeof(cmd), "timestep %.17g", dem_dt);
    lmp_cmd(cmd);
    S.last_dt = dem_dt;
    pre = TRUE;
  }
  snprintf(cmd, sizeof(cmd), "run %d pre %s post no", nsub, pre ? "yes" : "no");
  lmp_cmd(cmd);
  S.first_run = FALSE;

  const double atime = *(double *)lammps_extract_global(S.lmp, "atime");
  if (fabs(atime - time_new) > 1.0e-9 * fmax(1.0, fabs(time_new))) {
    GOMA_WH(GOMA_ERROR, "CFD-DEM: LAMMPS time %.12g differs from goma time %.12g", atime,
            time_new);
  }
  P0PRINTF("CFD-DEM: LAMMPS advanced %d steps of %g to t=%g\n", nsub, dem_dt, atime);
  if (S.walls_on) {
    const double werr = wall_position_error();
    if (werr > 1.0e-9 * fmax(1.0, S.grid_h[0]))
      GOMA_WH(GOMA_ERROR, "CFD-DEM: DEM walls are %g off the mesh after the run", werr);
  }

  /* time-averaged drag actually applied to each particle over the interval */
  if (S.np > 0)
    MPI_Allreduce(MPI_IN_PLACE, S.drag_acc, 3 * S.np, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  const int nsteps = nsub;
  const int np_old = S.np;
  int *pid_old = malloc(MAX(np_old, 1) * sizeof(int));
  double *fluid_force_old = malloc(3 * MAX(np_old, 1) * sizeof(double));
  memcpy(pid_old, S.pid, np_old * sizeof(int));
  for (int q = 0; q < 3 * np_old; q++)
    fluid_force_old[q] = S.drag_acc[q] / nsteps;

  /* 3. new particle state -> eps and fluid reaction for the next goma step */
  gather_particles();
  double *fluid_force = calloc(3 * MAX(S.np, 1), sizeof(double));
  for (int q = 0; q < np_old; q++) {
    const int id = pid_old[q];
    const int p = (id <= S.id_max) ? S.id_to_index[id] : -1;
    if (p >= 0)
      for (int k = 0; k < 3; k++)
        fluid_force[3 * p + k] = fluid_force_old[3 * q + k];
  }
  memcpy(S.node_eps_old, S.node_eps, S.num_nodes * sizeof(double));
  S.eps_dt = dt;
  compute_void_fraction();
  compute_reaction_field(fluid_force);

  free(pid_old);
  free(fluid_force_old);
  free(fluid_force);
  return 0;
}

void cfd_dem_finalize(void) {
  if (S.lmp != NULL) {
    lammps_close(S.lmp);
    S.lmp = NULL;
  }
  free(S.shape);
  free(S.nverts);
  free(S.bbox);
  free(S.hi_ptr);
  free(S.hi_node);
  free(S.hi_wt);
  free(S.bin_ptr);
  free(S.bin_elem);
  free(S.is_vertex);
  free(S.node_vol);
  free(S.node_eps);
  free(S.node_eps_old);
  for (int k = 0; k < DIM; k++) {
    free(S.node_f[k]);
    free(S.xc[k]);
  }
  free(S.wall_gid);
  free(S.wall_owner_loc);
  free(S.seg);
  free(S.wall_x);
  free(S.wall_v);
  free(S.wall_pt);
  free(S.pid);
  free(S.px);
  free(S.pv);
  free(S.prad);
  free(S.pelem);
  free(S.pxi);
  free(S.powner);
  free(S.beta);
  free(S.ufl);
  free(S.fextra);
  free(S.drag_acc);
  free(S.id_to_index);
  memset(&S, 0, sizeof(S));
}

#else /* !GOMA_ENABLE_LAMMPS */

int cfd_dem_init(Exo_DB *exo, Dpi *dpi, double *x, double time) {
  (void)exo, (void)dpi, (void)x, (void)time;
  GOMA_EH(GOMA_ERROR, "CFD-DEM coupling requires Goma built with -DENABLE_LAMMPS=ON");
  return -1;
}
int cfd_dem_apply_void_fraction(double *x, double *xdot) {
  (void)x, (void)xdot;
  return -1;
}
int cfd_dem_advance(double *x,
                    double *x_old,
                    double *xdot,
                    double *xdot_old,
                    double time_old,
                    double time_new,
                    Exo_DB *exo,
                    Dpi *dpi) {
  (void)x, (void)x_old, (void)xdot, (void)xdot_old, (void)time_old, (void)time_new, (void)exo,
      (void)dpi;
  return -1;
}
void cfd_dem_finalize(void) {}

#endif /* GOMA_ENABLE_LAMMPS */
