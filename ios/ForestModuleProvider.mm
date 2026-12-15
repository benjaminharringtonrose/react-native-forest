#import "ForestModuleProvider.h"

#import "NativeForestModule.h"

@implementation ForestModuleProvider

- (std::shared_ptr<facebook::react::TurboModule>)getTurboModule:
    (const facebook::react::ObjCTurboModule::InitParams&)params {
  return std::make_shared<facebook::react::NativeForestModule>(params.jsInvoker);
}

@end
