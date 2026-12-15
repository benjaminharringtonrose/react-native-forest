---
title: Installation
group: Getting started
---

# Installation

## Requirements

| | Minimum |
|---|---|
| React Native | **0.87**, with the New Architecture (the default since 0.76) |
| iOS | the deployment target of your React Native version |
| Android | the `minSdkVersion` of your React Native version |
| Platforms | iOS and Android. Web is not supported. |

The library is a pure C++ TurboModule. The example app and CI use React Native 0.89. Swift Package Manager support needs 0.87 or newer.

## Add the package

```sh
npm install react-native-forest
```

### iOS

There is no separate install step. The package ships a `Package.swift` and a podspec, so it links whichever way your app gets React Native:

- **Swift Package Manager** (React Native 0.87+, an app set up with `npx react-native spm`): React Native autolinks the package from its `Package.swift`. `npx react-native run-ios` syncs the Swift packages before it builds. If you build from Xcode instead, run `npx react-native spm sync` once after installing.
- **CocoaPods**: `npx react-native run-ios` runs `pod install` for you when your native dependencies change. You don't need to run it yourself.

### Android

There is nothing to do. Autolinking adds the C++ sources to your app's native build (`libappmodules.so`), so there is no Gradle module and no Java or Kotlin code.

Rebuild the app after installing (`npx react-native run-ios` / `run-android`). A Metro reload is not enough, because the package contains native code.

## Expo

The package contains native code, so it does not run in Expo Go. Use a [development build](https://docs.expo.dev/develop/development-builds/introduction/). No config plugin should be needed: Expo's autolinking recognises pure C++ modules on Android, and uses the podspec on iOS. This hasn't been tested in an Expo app yet.

## Check that it works

```ts
import { nativeVersion } from 'react-native-forest';

console.log(nativeVersion()); // "0.1.0"
```

`nativeVersion()` installs the JSI bindings on first use. If the native module isn't in the app binary, it throws React Native's `TurboModuleRegistry.getEnforcing(...): 'Forest' could not be found`. See [Troubleshooting](#troubleshooting) if that happens.

## How the module is loaded

Importing `react-native-forest` does no native work, so it is safe to import in tests or on web. The first call to any function installs the bindings at `globalThis.__forest`. After that, every call goes straight from JavaScript to C++.
