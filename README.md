# TinyJAX

Make scalar reverse-mode differentiation inspectable and checkable.

**Status: tested local core, not the complete production system described in the brief.**

![Implemented architecture](architecture.svg)

## Run and verify

```sh
python3 -m unittest discover -s tests -v
```

## Verified evidence

2 tests passed; gradients checked at 101 inputs to six decimal places against central finite differences. Shared-node and repeated-backward behavior checked.

## Architecture and decisions

Python expression → Value graph → Topological traversal → Reverse accumulation → Finite differences.

The small local core isolates correctness invariants before introducing network services. Tests run without cloud accounts or credentials. All sample inputs are synthetic; employer/client code and data are excluded. This repository is an independent portfolio project, not evidence of past employer deployment.

## Scope still to build

Array tensors, graph-transform vmap, generated-code JIT, JAX comparison, fused C++/CUDA op, profiler evidence, GPU benchmarks, and sharding are not implemented. Independent educational implementation; not affiliated with JAX.

## Next engineering milestone

Add integration tests and realistic failure injection before introducing the distributed components above. Keep benchmark inputs, hardware, methodology, and raw output with any future performance claim. Do not replace missing measurements with target numbers.
