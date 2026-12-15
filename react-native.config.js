/**
 * react-native-forest is a pure C++ TurboModule. On Android there is no
 * Gradle project: autolinking adds cpp/CMakeLists.txt to the app's native
 * build and registers NativeForestModule with the TurboModule manager.
 * iOS is handled by Package.swift (Swift Package Manager apps) or the podspec
 * (CocoaPods apps), plus codegenConfig.ios.modulesProvider.
 */
module.exports = {
  dependency: {
    platforms: {
      android: {
        sourceDir: 'cpp',
        cxxModuleCMakeListsPath: 'CMakeLists.txt',
        cxxModuleCMakeListsModuleName: 'react-native-forest',
        cxxModuleHeaderName: 'NativeForestModule',
      },
    },
  },
};
