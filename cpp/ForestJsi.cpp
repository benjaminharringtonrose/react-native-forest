#include "ForestJsi.h"

#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "ForestModel.h"

namespace forest {

namespace jsi = facebook::jsi;

namespace {

constexpr const char* kVersion = "0.1.0";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

jsi::Function fn(jsi::Runtime& rt, const char* name, unsigned int argc, jsi::HostFunctionType body) {
  return jsi::Function::createFromHostFunction(rt, jsi::PropNameID::forAscii(rt, name), argc, std::move(body));
}

[[noreturn]] void throwJs(jsi::Runtime& rt, const std::string& msg) {
  throw jsi::JSError(rt, "[react-native-forest] " + msg);
}

std::string optionalString(jsi::Runtime& rt, const jsi::Value* args, size_t count, size_t i) {
  if (i >= count || args[i].isUndefined() || args[i].isNull()) return "";
  if (!args[i].isString()) throwJs(rt, "expected a string argument");
  return args[i].asString(rt).utf8(rt);
}

enum class TypedKind { None, Float64, Float32, Uint8, Other };

struct TypedView {
  TypedKind kind = TypedKind::None;
  size_t length = 0;  // element count
  size_t byteOffset = 0;
  size_t byteLength = 0;
};

// Identifies typed arrays without relying on engine-specific JSI extensions.
TypedView inspectTypedArray(jsi::Runtime& rt, const jsi::Object& obj) {
  TypedView v;
  jsi::Value buffer = obj.getProperty(rt, "buffer");
  if (!buffer.isObject() || !buffer.asObject(rt).isArrayBuffer(rt)) return v;
  jsi::Object global = rt.global();
  auto isInstance = [&](const char* ctor) {
    jsi::Value c = global.getProperty(rt, ctor);
    return c.isObject() && c.asObject(rt).isFunction(rt) && obj.instanceOf(rt, c.asObject(rt).asFunction(rt));
  };
  if (isInstance("Float64Array"))
    v.kind = TypedKind::Float64;
  else if (isInstance("Float32Array"))
    v.kind = TypedKind::Float32;
  else if (isInstance("Uint8Array"))
    v.kind = TypedKind::Uint8;
  else if (obj.hasProperty(rt, "BYTES_PER_ELEMENT"))
    v.kind = TypedKind::Other;
  else
    return v;  // DataView or something else with a buffer
  v.length = static_cast<size_t>(obj.getProperty(rt, "length").asNumber());
  v.byteOffset = static_cast<size_t>(obj.getProperty(rt, "byteOffset").asNumber());
  v.byteLength = static_cast<size_t>(obj.getProperty(rt, "byteLength").asNumber());
  return v;
}

uint8_t* typedArrayData(jsi::Runtime& rt, const jsi::Object& obj, const TypedView& v) {
  jsi::ArrayBuffer buf = obj.getProperty(rt, "buffer").asObject(rt).getArrayBuffer(rt);
  if (v.byteOffset + v.byteLength > buf.size(rt)) throwJs(rt, "typed array is out of bounds of its buffer");
  return buf.data(rt) + v.byteOffset;
}

// Reads model bytes from a string, ArrayBuffer or Uint8Array (copying them).
std::string readModelSource(jsi::Runtime& rt, const jsi::Value& v) {
  if (v.isString()) return v.asString(rt).utf8(rt);
  if (v.isObject()) {
    jsi::Object obj = v.asObject(rt);
    if (obj.isArrayBuffer(rt)) {
      jsi::ArrayBuffer ab = obj.getArrayBuffer(rt);
      return std::string(reinterpret_cast<const char*>(ab.data(rt)), ab.size(rt));
    }
    TypedView tv = inspectTypedArray(rt, obj);
    if (tv.kind != TypedKind::None) {
      const uint8_t* p = typedArrayData(rt, obj, tv);
      return std::string(reinterpret_cast<const char*>(p), tv.byteLength);
    }
  }
  throwJs(rt, "model source must be a string, ArrayBuffer or Uint8Array");
}

jsi::Object makeFloat64Array(jsi::Runtime& rt, size_t n, double*& data) {
  jsi::Function ctor = rt.global().getPropertyAsFunction(rt, "Float64Array");
  jsi::Object arr = ctor.callAsConstructor(rt, static_cast<double>(n)).asObject(rt);
  if (n == 0) {
    data = nullptr;
    return arr;
  }
  jsi::ArrayBuffer buf = arr.getProperty(rt, "buffer").asObject(rt).getArrayBuffer(rt);
  data = reinterpret_cast<double*>(buf.data(rt));
  return arr;
}

jsi::Object makeError(jsi::Runtime& rt, const std::string& msg) {
  return rt.global()
      .getPropertyAsFunction(rt, "Error")
      .callAsConstructor(rt, jsi::String::createFromUtf8(rt, "[react-native-forest] " + msg))
      .asObject(rt);
}

PredictOptions readOptions(jsi::Runtime& rt, const jsi::Value* args, size_t count, size_t i) {
  PredictOptions o;
  o.numThreads = 0;  // JS default: automatic (small batches still run inline)
  if (i >= count || args[i].isUndefined() || args[i].isNull()) return o;
  if (!args[i].isObject()) throwJs(rt, "options must be an object");
  jsi::Object obj = args[i].asObject(rt);
  auto num = [&](const char* key, int32_t& out) {
    jsi::Value v = obj.getProperty(rt, key);
    if (v.isUndefined() || v.isNull()) return;
    if (!v.isNumber() || !std::isfinite(v.asNumber()))
      throwJs(rt, std::string("option '") + key + "' must be a number");
    out = static_cast<int32_t>(v.asNumber());
  };
  jsi::Value raw = obj.getProperty(rt, "rawScore");
  if (!raw.isUndefined() && !raw.isNull()) {
    if (!raw.isBool()) throwJs(rt, "option 'rawScore' must be a boolean");
    o.rawScore = raw.getBool();
  }
  num("iterationBegin", o.iterationBegin);
  num("iterationEnd", o.iterationEnd);
  num("numThreads", o.numThreads);
  return o;
}

// Feature matrix extracted from a JS value. Either points into a typed array
// (zero copy) or owns a converted copy.
struct Input {
  const double* f64 = nullptr;
  const float* f32 = nullptr;
  size_t rows = 0;
  size_t stride = 0;
  std::vector<double> owned64;
  std::vector<float> owned32;

  // Makes the input self-contained so it can outlive the JS call.
  void detach() {
    if (f64 && owned64.empty()) {
      owned64.assign(f64, f64 + rows * stride);
      f64 = owned64.data();
    }
    if (f32 && owned32.empty()) {
      owned32.assign(f32, f32 + rows * stride);
      f32 = owned32.data();
    }
  }
};

double cellValue(jsi::Runtime& rt, const jsi::Value& v) {
  if (v.isNumber()) return v.asNumber();
  if (v.isNull() || v.isUndefined()) return std::numeric_limits<double>::quiet_NaN();
  if (v.isBool()) return v.getBool() ? 1.0 : 0.0;
  throwJs(rt, "feature values must be numbers, null or undefined");
}

void readRow(jsi::Runtime& rt, const jsi::Array& row, size_t numFeatures, double* out, size_t rowIndex) {
  const size_t len = row.size(rt);
  if (len != numFeatures) {
    throwJs(rt, "row " + std::to_string(rowIndex) + " has " + std::to_string(len) + " values but the model expects " +
                    std::to_string(numFeatures));
  }
  for (size_t j = 0; j < len; ++j) out[j] = cellValue(rt, row.getValueAtIndex(rt, j));
}

// Shapes are resolved before any allocation; pointers into typed arrays are
// fetched by resolveInputData() after the output buffer has been created.
struct InputShape {
  bool typed = false;
  TypedView view;
  size_t rows = 0;
};

InputShape inspectInput(jsi::Runtime& rt, const jsi::Value& v, size_t numFeatures) {
  InputShape s;
  if (!v.isObject()) throwJs(rt, "input must be a Float32Array, Float64Array, number[] or number[][]");
  jsi::Object obj = v.asObject(rt);
  if (obj.isArray(rt)) {
    jsi::Array arr = obj.getArray(rt);
    const size_t n = arr.size(rt);
    if (n == 0) return s;
    jsi::Value first = arr.getValueAtIndex(rt, 0);
    if (first.isObject() && first.asObject(rt).isArray(rt)) {
      s.rows = n;
    } else {
      s.rows = 1;  // a single row
    }
    return s;
  }
  TypedView tv = inspectTypedArray(rt, obj);
  if (tv.kind == TypedKind::Float64 || tv.kind == TypedKind::Float32) {
    if (numFeatures == 0) throwJs(rt, "model has no features");
    if (tv.length % numFeatures != 0) {
      throwJs(rt, "typed array length " + std::to_string(tv.length) + " is not a multiple of the model's " +
                      std::to_string(numFeatures) + " features");
    }
    s.typed = true;
    s.view = tv;
    s.rows = tv.length / numFeatures;
    return s;
  }
  if (tv.kind != TypedKind::None) throwJs(rt, "typed array input must be a Float32Array or Float64Array");
  throwJs(rt, "input must be a Float32Array, Float64Array, number[] or number[][]");
}

Input resolveInputData(jsi::Runtime& rt, const jsi::Value& v, const InputShape& s, size_t numFeatures) {
  Input in;
  in.rows = s.rows;
  in.stride = numFeatures;
  if (s.rows == 0) {
    in.f64 = in.owned64.data();
    return in;
  }
  jsi::Object obj = v.asObject(rt);
  if (s.typed) {
    uint8_t* p = typedArrayData(rt, obj, s.view);
    if (s.view.kind == TypedKind::Float64)
      in.f64 = reinterpret_cast<const double*>(p);
    else
      in.f32 = reinterpret_cast<const float*>(p);
    return in;
  }
  jsi::Array arr = obj.getArray(rt);
  in.owned64.resize(s.rows * numFeatures);
  if (s.rows == 1 && !(arr.size(rt) > 0 && arr.getValueAtIndex(rt, 0).isObject())) {
    readRow(rt, arr, numFeatures, in.owned64.data(), 0);
  } else {
    for (size_t r = 0; r < s.rows; ++r) {
      jsi::Value row = arr.getValueAtIndex(rt, r);
      if (!row.isObject() || !row.asObject(rt).isArray(rt))
        throwJs(rt, "row " + std::to_string(r) + " is not an array");
      readRow(rt, row.asObject(rt).getArray(rt), numFeatures, in.owned64.data() + r * numFeatures, r);
    }
  }
  in.f64 = in.owned64.data();
  return in;
}

enum class Op { Predict, PredictLeaf };

size_t outputSize(const Model& m, Op op, const PredictOptions& o, size_t rows) {
  return rows * (op == Op::Predict ? static_cast<size_t>(m.outputsPerRow(o)) : m.leafCount(o));
}

void run(const Model& m, Op op, const Input& in, const PredictOptions& o, double* out) {
  if (in.rows == 0) return;
  if (op == Op::Predict) {
    if (in.f32)
      m.predict(in.f32, in.rows, in.stride, o, out);
    else
      m.predict(in.f64, in.rows, in.stride, o, out);
  } else {
    if (in.f32)
      m.predictLeaf(in.f32, in.rows, in.stride, o, out);
    else
      m.predictLeaf(in.f64, in.rows, in.stride, o, out);
  }
}

// Creates a Promise and hands its settle functions to `start`.
struct Deferred {
  jsi::Value resolve;
  jsi::Value reject;
};

jsi::Value makePromise(jsi::Runtime& rt, std::function<void(jsi::Runtime&, std::shared_ptr<Deferred>)> start) {
  jsi::Function promiseCtor = rt.global().getPropertyAsFunction(rt, "Promise");
  auto executor = fn(rt, "executor", 2,
                     [start = std::move(start)](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t) {
                       auto d = std::make_shared<Deferred>();
                       d->resolve = jsi::Value(rt, args[0]);
                       d->reject = jsi::Value(rt, args[1]);
                       start(rt, std::move(d));
                       return jsi::Value::undefined();
                     });
  return promiseCtor.callAsConstructor(rt, executor);
}

void rejectWith(jsi::Runtime& rt, const std::shared_ptr<Deferred>& d, const std::string& msg) {
  d->reject.asObject(rt).asFunction(rt).call(rt, makeError(rt, msg));
}

// Runs `work` on a background thread, then `finish` on the JS thread.
// Exceptions from `work` reject the promise.
template <typename Result>
void runInBackground(JsDispatcher dispatcher, std::shared_ptr<Deferred> deferred, std::function<Result()> work,
                     std::function<jsi::Value(jsi::Runtime&, Result&)> finish) {
  std::thread([dispatcher = std::move(dispatcher), deferred = std::move(deferred), work = std::move(work),
               finish = std::move(finish)]() mutable {
    auto result = std::make_shared<Result>();
    std::string error;
    try {
      *result = work();
    } catch (const std::exception& e) {
      error = e.what();
      if (error.empty()) error = "unknown error";
    } catch (...) {
      error = "unknown error";
    }
    // Move every JS-owned handle into the callback so it is released on the
    // JS thread.
    dispatcher([deferred = std::move(deferred), result = std::move(result), error = std::move(error),
                finish = std::move(finish)](jsi::Runtime& rt) {
      if (!error.empty()) {
        rejectWith(rt, deferred, error);
        return;
      }
      try {
        jsi::Value v = finish(rt, *result);
        deferred->resolve.asObject(rt).asFunction(rt).call(rt, v);
      } catch (const jsi::JSError& e) {
        deferred->reject.asObject(rt).asFunction(rt).call(rt, jsi::Value(rt, e.value()));
      } catch (const std::exception& e) {
        rejectWith(rt, deferred, e.what());
      }
    });
  }).detach();
}

// ---------------------------------------------------------------------------
// Model host object
// ---------------------------------------------------------------------------

class ModelHostObject : public jsi::HostObject, public std::enable_shared_from_this<ModelHostObject> {
 public:
  ModelHostObject(std::shared_ptr<Model> model, JsDispatcher dispatcher)
      : model_(std::move(model)), dispatcher_(std::move(dispatcher)) {}

  jsi::Value get(jsi::Runtime& rt, const jsi::PropNameID& prop) override {
    const std::string name = prop.utf8(rt);
    if (name == "isDisposed") return jsi::Value(model_ == nullptr);
    if (name == "dispose") {
      auto self = shared_from_this();
      return fn(rt, "dispose", 0, [self](jsi::Runtime&, const jsi::Value&, const jsi::Value*, size_t) {
        self->model_.reset();
        return jsi::Value::undefined();
      });
    }
    if (name == "predict" || name == "predictLeaf") {
      const Op op = name == "predict" ? Op::Predict : Op::PredictLeaf;
      auto self = shared_from_this();
      return fn(rt, name.c_str(), 2,
                [self, op](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t count) {
                  return self->predictSync(rt, op, args, count);
                });
    }
    if ((name == "predictAsync" || name == "predictLeafAsync") && dispatcher_) {
      const Op op = name == "predictAsync" ? Op::Predict : Op::PredictLeaf;
      auto self = shared_from_this();
      return fn(rt, name.c_str(), 2,
                [self, op](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t count) {
                  return self->predictAsync(rt, op, args, count);
                });
    }

    // Metadata.
    const Model* m = model_.get();
    if (name == "format") return m ? jsi::String::createFromAscii(rt, formatName(m->format)) : jsi::Value::undefined();
    if (name == "objective") return m ? jsi::String::createFromUtf8(rt, m->objective) : jsi::Value::undefined();
    if (name == "numFeatures") return m ? jsi::Value(m->numFeatures) : jsi::Value::undefined();
    if (name == "numOutputs") return m ? jsi::Value(m->numGroups) : jsi::Value::undefined();
    if (name == "numTrees") return m ? jsi::Value(static_cast<double>(m->numTrees())) : jsi::Value::undefined();
    if (name == "numIterations") return m ? jsi::Value(m->numIterations()) : jsi::Value::undefined();
    if (name == "treesPerIteration") return m ? jsi::Value(m->treesPerIteration) : jsi::Value::undefined();
    if (name == "memoryUsage") return m ? jsi::Value(static_cast<double>(m->memoryUsage())) : jsi::Value::undefined();
    if (name == "featureNames") {
      if (!m) return jsi::Value::undefined();
      jsi::Array arr(rt, m->featureNames.size());
      for (size_t i = 0; i < m->featureNames.size(); ++i)
        arr.setValueAtIndex(rt, i, jsi::String::createFromUtf8(rt, m->featureNames[i]));
      return arr;
    }
    return jsi::Value::undefined();
  }

  void set(jsi::Runtime& rt, const jsi::PropNameID& prop, const jsi::Value&) override {
    throwJs(rt, "Model is read-only (tried to set '" + prop.utf8(rt) + "')");
  }

  std::vector<jsi::PropNameID> getPropertyNames(jsi::Runtime& rt) override {
    std::vector<jsi::PropNameID> names;
    for (const char* n :
         {"format", "objective", "numFeatures", "numOutputs", "numTrees", "numIterations", "treesPerIteration",
          "featureNames", "memoryUsage", "isDisposed", "predict", "predictLeaf", "dispose"}) {
      names.push_back(jsi::PropNameID::forAscii(rt, n));
    }
    if (dispatcher_) {
      names.push_back(jsi::PropNameID::forAscii(rt, "predictAsync"));
      names.push_back(jsi::PropNameID::forAscii(rt, "predictLeafAsync"));
    }
    return names;
  }

 private:
  std::shared_ptr<Model> model_;
  JsDispatcher dispatcher_;

  std::shared_ptr<Model> requireModel(jsi::Runtime& rt) {
    if (!model_) throwJs(rt, "model has been disposed");
    return model_;
  }

  jsi::Value predictSync(jsi::Runtime& rt, Op op, const jsi::Value* args, size_t count) {
    std::shared_ptr<Model> m = requireModel(rt);
    if (count < 1) throwJs(rt, "predict() requires an input");
    const PredictOptions opts = readOptions(rt, args, count, 1);
    const size_t nf = static_cast<size_t>(m->numFeatures);
    const InputShape shape = inspectInput(rt, args[0], nf);
    double* out = nullptr;
    jsi::Object result = makeFloat64Array(rt, outputSize(*m, op, opts, shape.rows), out);
    const Input in = resolveInputData(rt, args[0], shape, nf);
    try {
      run(*m, op, in, opts, out);
    } catch (const std::exception& e) {
      throwJs(rt, e.what());
    }
    return result;
  }

  jsi::Value predictAsync(jsi::Runtime& rt, Op op, const jsi::Value* args, size_t count) {
    std::shared_ptr<Model> m = requireModel(rt);
    if (count < 1) throwJs(rt, "predictAsync() requires an input");
    const PredictOptions opts = readOptions(rt, args, count, 1);
    const size_t nf = static_cast<size_t>(m->numFeatures);
    const InputShape shape = inspectInput(rt, args[0], nf);
    // Copy the input: the JS array may be mutated or collected while we run.
    auto in = std::make_shared<Input>(resolveInputData(rt, args[0], shape, nf));
    in->detach();
    JsDispatcher dispatcher = dispatcher_;
    return makePromise(rt, [m, op, opts, in, dispatcher](jsi::Runtime&, std::shared_ptr<Deferred> d) {
      runInBackground<std::vector<double>>(
          dispatcher, std::move(d),
          [m, op, opts, in]() {
            std::vector<double> out(outputSize(*m, op, opts, in->rows));
            run(*m, op, *in, opts, out.data());
            return out;
          },
          [](jsi::Runtime& rt, std::vector<double>& out) -> jsi::Value {
            double* p = nullptr;
            jsi::Object arr = makeFloat64Array(rt, out.size(), p);
            if (!out.empty()) std::memcpy(p, out.data(), out.size() * sizeof(double));
            return arr;
          });
    });
  }
};

jsi::Value wrapModel(jsi::Runtime& rt, std::shared_ptr<Model> m, const JsDispatcher& dispatcher) {
  return jsi::Object::createFromHostObject(rt, std::make_shared<ModelHostObject>(std::move(m), dispatcher));
}

}  // namespace

void installForest(jsi::Runtime& rt, JsDispatcher dispatcher) {
  jsi::Object api(rt);
  api.setProperty(rt, "version", jsi::String::createFromAscii(rt, kVersion));

  api.setProperty(
      rt, "loadModel",
      fn(rt, "loadModel", 2, [dispatcher](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t count) {
        if (count < 1) throwJs(rt, "loadModel() requires a model source");
        const std::string bytes = readModelSource(rt, args[0]);
        const std::string hint = optionalString(rt, args, count, 1);
        std::shared_ptr<Model> m;
        try {
          m = loadModel(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), hint);
        } catch (const std::exception& e) {
          throwJs(rt, e.what());
        }
        return wrapModel(rt, std::move(m), dispatcher);
      }));

  api.setProperty(rt, "loadModelFromFile",
                  fn(rt, "loadModelFromFile", 2,
                     [dispatcher](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t count) {
                       if (count < 1 || !args[0].isString()) throwJs(rt, "loadModelFromFile() requires a path");
                       const std::string path = args[0].asString(rt).utf8(rt);
                       const std::string hint = optionalString(rt, args, count, 1);
                       std::shared_ptr<Model> m;
                       try {
                         m = loadModelFromFile(path, hint);
                       } catch (const std::exception& e) {
                         throwJs(rt, e.what());
                       }
                       return wrapModel(rt, std::move(m), dispatcher);
                     }));

  if (dispatcher) {
    auto finishModel = [dispatcher](jsi::Runtime& rt, std::shared_ptr<Model>& m) {
      return wrapModel(rt, m, dispatcher);
    };

    api.setProperty(
        rt, "loadModelAsync",
        fn(rt, "loadModelAsync", 2,
           [dispatcher, finishModel](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t count) {
             if (count < 1) throwJs(rt, "loadModelAsync() requires a model source");
             auto bytes = std::make_shared<std::string>(readModelSource(rt, args[0]));
             const std::string hint = optionalString(rt, args, count, 1);
             return makePromise(rt, [=](jsi::Runtime&, std::shared_ptr<Deferred> d) {
               runInBackground<std::shared_ptr<Model>>(
                   dispatcher, std::move(d),
                   [bytes, hint]() {
                     return loadModel(reinterpret_cast<const uint8_t*>(bytes->data()), bytes->size(), hint);
                   },
                   finishModel);
             });
           }));

    api.setProperty(
        rt, "loadModelFromFileAsync",
        fn(rt, "loadModelFromFileAsync", 2,
           [dispatcher, finishModel](jsi::Runtime& rt, const jsi::Value&, const jsi::Value* args, size_t count) {
             if (count < 1 || !args[0].isString()) throwJs(rt, "loadModelFromFileAsync() requires a path");
             const std::string path = args[0].asString(rt).utf8(rt);
             const std::string hint = optionalString(rt, args, count, 1);
             return makePromise(rt, [=](jsi::Runtime&, std::shared_ptr<Deferred> d) {
               runInBackground<std::shared_ptr<Model>>(
                   dispatcher, std::move(d), [path, hint]() { return loadModelFromFile(path, hint); }, finishModel);
             });
           }));
  }

  rt.global().setProperty(rt, "__forest", std::move(api));
}

}  // namespace forest
