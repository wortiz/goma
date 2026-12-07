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

#ifdef GOMA_ENABLE_SACADO

#include <cmath>
#include <vector>

#include "ad/fill.h"
#include "ad/momentum.h"
#include "ad/stabilization.h"
#include "ad/structs.h"
#include "ad/util.h"

extern "C" {
#include "el_elm.h"
#include "el_geom.h"
#include "mm_as.h"
#include "mm_as_const.h"
#include "mm_as_structs.h"
#include "mm_eh.h"
#include "mm_fill_fill.h"
#include "mm_mp.h"
#include "mm_mp_const.h"
#include "mm_mp_structs.h"
#include "rf_fem.h"
#include "rf_fem_const.h"
#include "std.h"
}

/*
 * ad_assemble_fill -- AutoDiff version of assemble_fill (mm_fill_fill.c)
 *
 * Residual is assembled with ADType quantities from ad_fv and the Jacobian
 * is extracted from the derivatives of the residual.
 *
 * Supported:
 *   - R_FILL equation (level set / fill function F)
 *   - VELOCITY1..3 advecting velocities (with ALE mesh motion via ad_fv->x_dot)
 *   - Fill weight functions: TG, EXPLICIT, GALERKIN, SUPG_GP, SUPG_SHAKIB
 *     (SUPG variants use ad_supg_tau_shakib)
 *   - Level set options: Semi_Implicit_Integration, Toure_Penalty, YZbeta,
 *     Enable_Div_Term, PSPG advection correction (via ad_calc_pspg)
 *
 * Not supported (errors out): lubrication velocities, extension velocity,
 * Eulerian solid mechanics velocities, porous media, R_PHASE equations and
 * the old centroid-based FILL_WEIGHT_SUPG.
 */
extern "C" int ad_assemble_fill(double tt,
                                double dt,
                                const PG_DATA *pg_data,
                                const int applied_eqn,
                                double xi[3],
                                Exo_DB *exo,
                                double time,
                                struct LS_Mass_Lumped_Penalty *mass_lumped_penalty) {
  (void)xi;
  (void)exo;
  int status = 0;
  int eqn = applied_eqn;

  if (!pd->e[pg->imtrx][eqn]) {
    return (status);
  }

  if (eqn != R_FILL) {
    GOMA_EH(GOMA_ERROR, "ad_assemble_fill only supports R_FILL");
    return -1;
  }

  if (pd->e[pg->imtrx][R_LUBP] || pd->e[pg->imtrx][R_LUBP_2]) {
    GOMA_EH(GOMA_ERROR, "ad_assemble_fill does not support lubrication velocities");
    return -1;
  }

  if (pd->e[pg->imtrx][R_EXT_VELOCITY]) {
    GOMA_EH(GOMA_ERROR, "ad_assemble_fill does not support extension velocity");
    return -1;
  }

  if (pd->TimeIntegration != STEADY && pd->etm[pg->imtrx][R_SOLID1][(LOG2_MASS)] &&
      pd->MeshMotion == TOTAL_ALE) {
    GOMA_EH(GOMA_ERROR, "ad_assemble_fill does not support Eulerian solid mechanics");
    return -1;
  }

  int dim = pd->Num_Dim;
  int Fill_Weight_Fcn = tran->Fill_Weight_Fcn;

  if (Fill_Weight_Fcn == FILL_WEIGHT_SUPG) {
    GOMA_EH(GOMA_ERROR,
            "ad_assemble_fill does not support FILL_WEIGHT_SUPG, use SUPG_GP or SUPG_SHAKIB");
    return -1;
  }

  ADType d_area = fv->wt * ad_fv->detJ * fv->h3;

  int var = FILL;
  int dofs = ei[pg->imtrx]->dof[eqn];

  ADType F_dot = 0;
  if (pd->TimeIntegration != STEADY) {
    F_dot = ad_fv->F_dot;
  }
  ADType *grad_F = ad_fv->grad_F;

  dbl h_elem = 0.;
  for (int a = 0; a < dim; a++)
    h_elem += pg_data->hsquared[a];
  h_elem = sqrt(h_elem / ((double)dim));

  /* Velocities: only VELOCITY1..3 are supported */
  ADType v[DIM];
  dbl v_old[DIM];
  for (int a = 0; a < DIM; a++) {
    v[a] = 0;
    v_old[a] = 0;
  }
  if (pd->gv[VELOCITY1]) {
    for (int a = 0; a < VIM; a++) {
      v[a] = ad_fv->v[a];
      v_old[a] = fv_old->v[a];
    }
  }

  ADType x_dot[DIM];
  dbl x_dot_old[DIM];
  ADType v_rel[DIM];
  dbl v_rel_old[DIM];
  ADType v_dot_DF = 0;
  for (int a = 0; a < DIM; a++) {
    x_dot[a] = 0;
    x_dot_old[a] = 0;
    v_rel[a] = 0;
    v_rel_old[a] = 0;
  }
  if (pd->TimeIntegration != STEADY && pd->gv[MESH_DISPLACEMENT1]) {
    for (int a = 0; a < VIM; a++) {
      x_dot[a] = ad_fv->x_dot[a];
      x_dot_old[a] = fv_dot_old->x[a];
    }
  }
  for (int a = 0; a < VIM; a++) {
    v_rel[a] = v[a] - x_dot[a];
    v_rel_old[a] = v_old[a] - x_dot_old[a];
    v_dot_DF += v_rel[a] * grad_F[a];
  }

  /* SUPG tau, use AD Shakib form for both SUPG_GP and SUPG_SHAKIB */
  ADType supg_tau = 0;
  if (Fill_Weight_Fcn == FILL_WEIGHT_SUPG_SHAKIB || Fill_Weight_Fcn == FILL_WEIGHT_SUPG_GP) {
    ADType zero_diffusivity = 0;
    ad_supg_tau_shakib(supg_tau, dim, dt, zero_diffusivity, R_FILL);
  }

  /* v.grad(phi) */
  std::vector<ADType> v_dot_Dphi(dofs);
  for (int i = 0; i < dofs; i++) {
    v_dot_Dphi[i] = 0;
    for (int a = 0; a < VIM; a++) {
      v_dot_Dphi[i] += v_rel[a] * ad_fv->basis[eqn].grad_phi[i][a];
    }
  }

  dbl vmag_old = 0.;
  for (int a = 0; a < dim; a++) {
    vmag_old += fv_old->v[a] * fv_old->v[a];
  }
  vmag_old = sqrt(vmag_old);
  dbl tau_gls = 0.0;
  if (Fill_Weight_Fcn == FILL_WEIGHT_EXPLICIT) {
    tau_gls =
        1. / sqrt((2. / dt) * (2. / dt) + (2. * vmag_old / h_elem) * (2. * vmag_old / h_elem));
  }

  if (ls != NULL && ls->Semi_Implicit_Integration &&
      (Fill_Weight_Fcn == FILL_WEIGHT_SUPG_SHAKIB || Fill_Weight_Fcn == FILL_WEIGHT_SUPG_GP)) {
    F_dot = (ad_fv->F - fv_old->F) / dt;
    v_dot_DF = 0;
    for (int a = 0; a < VIM; a++) {
      v_dot_DF += (0.5 * (v[a] + fv_old->v[a])) * (0.5 * (grad_F[a] + fv_old->grad_F[a]));
    }

    for (int i = 0; i < dofs; i++) {
      v_dot_Dphi[i] = 0;
      for (int a = 0; a < VIM; a++) {
        v_dot_Dphi[i] += (0.5 * (v[a] + fv_old->v[a])) * ad_fv->basis[eqn].grad_phi[i][a];
      }
    }
  } else if (ls != NULL && !ls->Semi_Implicit_Integration &&
             (Fill_Weight_Fcn == FILL_WEIGHT_SUPG_SHAKIB ||
              Fill_Weight_Fcn == FILL_WEIGHT_SUPG_GP)) {
    F_dot = ad_fv->F_dot;
    v_dot_DF = 0;
    for (int a = 0; a < VIM; a++) {
      v_dot_DF += v[a] * grad_F[a];
    }

    for (int i = 0; i < dofs; i++) {
      v_dot_Dphi[i] = 0;
      for (int a = 0; a < VIM; a++) {
        v_dot_Dphi[i] += v[a] * ad_fv->basis[eqn].grad_phi[i][a];
      }
    }
  } else if (ls != NULL && ls->Semi_Implicit_Integration) {
    GOMA_EH(GOMA_ERROR, "Error Level Set Semi-Implicit Time Integration can only be used "
                        "with SUPG_GP and SUPG_SHAKIB");
    return -1;
  }

  /* Toure penalty */
  ADType p_e = 0;
  ADType inv_F_norm = 0;
  if (ls != NULL && ls->Toure_Penalty) {
    dbl p_e_val = 0;
    for (int i = 0; i < ei[pg->imtrx]->dof[R_FILL]; i++) {
      p_e_val += mass_lumped_penalty->penalty[i] * bf[R_FILL]->phi[i];
      if (ls->Semi_Implicit_Integration) {
        p_e_val += mass_lumped_penalty->penalty_old[i] * bf[R_FILL]->phi[i];
      }
    }
    if (ls->Semi_Implicit_Integration) {
      p_e_val *= 0.5;
    }

    if (af->Assemble_Jacobian && ad_fv->total_ad_variables > 0) {
      p_e = ADType(ad_fv->total_ad_variables, p_e_val);
      for (int k = 0; k < ei[pg->imtrx]->dof[R_FILL]; k++) {
        dbl d_p_e = 0;
        for (int i = 0; i < ei[pg->imtrx]->dof[R_FILL]; i++) {
          d_p_e += mass_lumped_penalty->d_penalty[i][k] * bf[R_FILL]->phi[i];
        }
        if (ls->Semi_Implicit_Integration) {
          d_p_e *= 0.5;
        }
        p_e.fastAccessDx(ad_fv->offset[FILL] + k) = d_p_e;
      }
    } else {
      p_e = p_e_val;
    }

    ADType F_norm = 0;
    for (int i = 0; i < dim; i++) {
      F_norm += grad_F[i] * grad_F[i];
    }
    F_norm = sqrt(F_norm);
    inv_F_norm = 1 / (F_norm + 1e-32);
  }

  /* YZbeta discontinuity capturing */
  ADType k_dc = 0;
  if (ls != NULL && ls->YZbeta != SC_NONE) {
    ADType strong_residual = fv_dot_old->F;
    for (int p = 0; p < VIM; p++) {
      strong_residual += v[p] * fv_old->grad_F[p];
    }
    dbl h_elem_dc = 0;
    for (int a = 0; a < ei[pg->imtrx]->ielem_dim; a++) {
      h_elem_dc += pg_data->hsquared[a];
    }
    h_elem_dc = sqrt(h_elem_dc / ((double)ei[pg->imtrx]->ielem_dim));

    dbl inner = 0;
    for (int i = 0; i < dim; i++) {
      inner += fv_old->grad_F[i] * fv_old->grad_F[i];
    }

    dbl inv_sqrt_inner = (1 / sqrt(inner + 1e-12));
    ADType dc1 = fabs(strong_residual) * inv_sqrt_inner * h_elem_dc * 0.5;
    ADType dc2 = fabs(strong_residual) * h_elem_dc * h_elem_dc * 0.25;

    ADType dc_avg = 0.5 * (dc1 + dc2);
    k_dc = (supg_tau < dc_avg) ? supg_tau : dc_avg;
  }

  ADType pspg[DIM] = {0.0, 0.0, 0.0};
  if (upd->PSPG_advection_correction) {
    ad_calc_pspg(pspg, time, tt, dt, pg_data);
  }

  /*
   * Residuals
   */
  std::vector<ADType> resid(dofs);
  for (int i = 0; i < dofs; i++) {
    resid[i] = 0;
  }

  int peqn = upd->ep[pg->imtrx][eqn];
  for (int i = 0; i < dofs; i++) {
    dbl phi_i = bf[eqn]->phi[i];
    ADType *grad_phi_i = ad_fv->basis[eqn].grad_phi[i];

    ADType mass = 0;
    ADType advection = 0;

    switch (Fill_Weight_Fcn) {
    case FILL_WEIGHT_TG: /* Taylor-Galerkin */
      mass = F_dot * phi_i;
      for (int a = 0; a < dim; a++) {
        advection += phi_i * 0.5 * (v_rel[a] + v_rel_old[a]) * grad_F[a];
      }
      advection += v_dot_Dphi[i] * v_dot_DF * dt * 0.5;
      break;

    case FILL_WEIGHT_EXPLICIT: {
      ADType wfcn = phi_i;
      for (int a = 0; a < dim; a++)
        wfcn += tau_gls * fv_old->v[a] * grad_phi_i[a];

      mass = F_dot * wfcn;
      for (int a = 0; a < dim; a++)
        advection += wfcn * v_rel_old[a] * grad_F[a];
    } break;

    case FILL_WEIGHT_G: /* Plain ol' Galerkin method */
      mass = F_dot * phi_i;
      advection = v_dot_DF * phi_i;
      break;

    case FILL_WEIGHT_SUPG_GP:
    case FILL_WEIGHT_SUPG_SHAKIB: {
      ADType wt_func = phi_i + supg_tau * v_dot_Dphi[i];

      mass = F_dot * wt_func;
      advection = v_dot_DF;

      if (upd->PSPG_advection_correction) {
        for (int a = 0; a < VIM; a++) {
          advection -= pspg[a] * grad_F[a];
        }
      }

      if (ls != NULL && ls->Enable_Div_Term) {
        ADType div_v = 0;
        for (int a = 0; a < VIM; a++) {
          div_v += ad_fv->grad_v[a][a];
        }
        advection += ad_fv->F * div_v;
      }

      advection *= wt_func;
    } break;

    default:
      GOMA_EH(GOMA_ERROR, "Unknown Fill_Weight_Fcn");
    }
    mass *= pd->etm[pg->imtrx][eqn][(LOG2_MASS)];
    advection *= pd->etm[pg->imtrx][eqn][(LOG2_ADVECTION)];

    ADType discontinuity_capturing = 0;
    for (int a = 0; a < dim; a++) {
      discontinuity_capturing += k_dc * grad_F[a] * grad_phi_i[a];
    }

    ADType source = 0;
    if (ls != NULL && ls->Toure_Penalty) {
      for (int a = 0; a < dim; a++) {
        source += p_e * grad_F[a] * inv_F_norm * grad_phi_i[a];
      }
    }

    resid[i] = (mass + advection + source + discontinuity_capturing) * d_area;
    if (af->Assemble_Residual) {
      lec->R[LEC_R_INDEX(peqn, i)] += resid[i].val();
    }
  }

  /*
   * Jacobian terms
   */
  if (af->Assemble_Jacobian) {
    for (int i = 0; i < dofs; i++) {
      for (var = V_FIRST; var < V_LAST; var++) {
        if (pd->v[pg->imtrx][var]) {
          int pvar = upd->vp[pg->imtrx][var];
          for (int j = 0; j < ei[pg->imtrx]->dof[var]; j++) {
            lec->J[LEC_J_INDEX(peqn, pvar, i, j)] += resid[i].dx(ad_fv->offset[var] + j);
          }
        }
      }
    }
  }

  return (status);
} /* end of ad_assemble_fill */

#endif // GOMA_ENABLE_SACADO
