// include/rudy/react_reconciler.h
// Rudy Native React Virtual DOM Reconciler & Tree Diffing Engine
#ifndef RUDY_REACT_RECONCILER_H
#define RUDY_REACT_RECONCILER_H

#include "rudy/core/value.h"
#include "rudy/core/object.h"

// Computes differential operations between two Virtual DOM trees
// react.diff(vnode_old, vnode_new) -> list of patch dictionaries
Value reactDiffNative(int argCount, Value* args);

// Applies a list of patches to a Virtual DOM tree
// react.patch(vnode, patches) -> updated vnode
Value reactPatchNative(int argCount, Value* args);

// Serializes patches to compact JSON format for over-the-wire client sync
// react.serialize_patches(patches) -> string
Value reactSerializePatchesNative(int argCount, Value* args);

// In-memory fullstack HTTP test client request dispatcher
// react.test_request(routes, method, path, headers, body) -> response dict
Value reactTestRequestNative(int argCount, Value* args);

// Registers reconciler and in-memory test runner functions into the react module
void registerReactReconciler(ObjModule* reactMod);

#endif // RUDY_REACT_RECONCILER_H
