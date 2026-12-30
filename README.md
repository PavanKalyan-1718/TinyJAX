# TinyJAX

[![CI](https://github.com/PavanKalyan-1718/TinyJAX/actions/workflows/test.yml/badge.svg)](https://github.com/PavanKalyan-1718/TinyJAX/actions)

Make scalar reverse-mode differentiation inspectable and checkable.

**Status: working local implementation. See limitations below.**

![Implemented architecture](architecture.svg)

## Run and verify

```sh
python3 -m unittest discover -s tests -v
```

## Verified evidence

Run `python3 demo.py` for a reproducible local report. The demo performs real local operations, not cloud deployment or production benchmarking.

The demo's maximum absolute gradient error was approximately `4.40e-10` over its 101 scalar inputs, compared with central finite differences at step `1e-6`. This is not a JAX comparison or a speedup measurement.

2 tests passed; gradients checked at 101 inputs to six decimal places against central finite differences. Shared-node and repeated-backward behavior checked.

## Architecture and decisions

Python expression → Value graph → Topological traversal → Reverse accumulation → Finite differences.

The small local core isolates correctness invariants before introducing network services. Tests run without cloud accounts or credentials. All sample inputs are synthetic; employer/client code and data are excluded. This repository contains project code, not employer implementation details.

## Scope still to build

Array tensors, graph-transform vmap, generated-code JIT, JAX comparison, fused C++/CUDA op, profiler evidence, GPU benchmarks, and sharding are not implemented. Independent educational implementation; not affiliated with JAX.

## Next engineering milestone

Add integration tests and realistic failure injection before introducing the distributed components above. Keep benchmark inputs, hardware, methodology, and raw output with any future performance claim. Do not replace missing measurements with target numbers.
