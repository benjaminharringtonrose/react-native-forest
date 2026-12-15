#include "NativeForestModule.h"

#include "ForestJsi.h"

namespace facebook::react {

NativeForestModule::NativeForestModule(std::shared_ptr<CallInvoker> jsInvoker)
    : TurboModule(kModuleName, std::move(jsInvoker)) {
  methodMap_["install"] = MethodMetadata{0, &NativeForestModule::install};
}

jsi::Value NativeForestModule::install(jsi::Runtime& rt, TurboModule& module, const jsi::Value*, size_t) {
  auto& self = static_cast<NativeForestModule&>(module);
  std::weak_ptr<CallInvoker> weakInvoker = self.jsInvoker_;
  forest::installForest(rt, [weakInvoker](std::function<void(jsi::Runtime&)>&& work) {
    if (auto invoker = weakInvoker.lock()) {
      invoker->invokeAsync(std::move(work));
    }
  });
  return jsi::Value(true);
}

}  // namespace facebook::react
