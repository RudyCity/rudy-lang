#ifndef RUDY_AI_ROUTER_TRAIN_H
#define RUDY_AI_ROUTER_TRAIN_H

#include "rudy/core/object.h"
#include <stdint.h>

// Trains the semantic topic-index router (k-means clustering over real
// embedding-derived hidden-state samples) and the optional cerebellar
// low-rank gate (supervised gradient descent against topic-derived block
// targets). Persisted weights are written into the model's state_dict as
// regular tensors and `router_trained` is set to "true".
//
//   model     : loaded .rmdl model dict (must have topic_index enabled)
//   samples   : number of hidden-state samples to cluster (default 512)
//   epochs    : cerebellum gradient-descent epochs (default 40)
//   lr        : cerebellum learning rate (default 0.05)
//   returns   : true when training and persistence succeeded
bool rmdlRouterTrainModel(ObjDict* model, int samples, int epochs, float lr);

int handleTrainRouterCommand(int argc, const char** argv);

#endif // RUDY_AI_ROUTER_TRAIN_H
