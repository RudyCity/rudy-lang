#ifndef RUDY_AI_DENDRITIC_PLASTICITY_H
#define RUDY_AI_DENDRITIC_PLASTICITY_H

#include "rudy/common.h"
#include "rudy/core/value.h"
#include "rudy/core/object.h"

// ============================================================================
// Biologically Plausible Local Learning & Synaptic Plasticity (v7.227.0)
// ============================================================================

// torch.plasticity.hebbian_step(layer, x, [post_target=None], [lr=0.01], [rule="oja"])
Value torchPlasticityHebbianStepNative(int argCount, Value* args);

// torch.plasticity.stdp_step(layer, pre_spikes, post_spikes, delta_t, [lr=0.01], [tau=20.0])
Value torchPlasticitySTDPStepNative(int argCount, Value* args);

// torch.plasticity.bcm_step(layer, x, [lr=0.01])
Value torchPlasticityBCMStepNative(int argCount, Value* args);

// Registration hook into torch.plasticity
void registerDendriticPlasticityModule(ObjModule* torchMod);

#endif // RUDY_AI_DENDRITIC_PLASTICITY_H
