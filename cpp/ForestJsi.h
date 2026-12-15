// JSI bindings for react-native-forest.
//
// install() defines `globalThis.__forest`, the object the TypeScript API in
// src/ wraps. The bindings only depend on jsi.h so they can be tested against a
// bare Hermes runtime; React Native integration lives in NativeForestModule.
#pragma once

#include <jsi/jsi.h>

#include <functional>
#include <memory>

namespace forest {

// Schedules `fn` to run on the JS thread with the runtime. Used to settle
// promises after work done on a background thread.
using JsDispatcher = std::function<void(std::function<void(facebook::jsi::Runtime&)>&&)>;

// Installs `globalThis.__forest`. `dispatcher` may be empty, in which case the
// *Async functions are not installed.
void installForest(facebook::jsi::Runtime& rt, JsDispatcher dispatcher);

}  // namespace forest
