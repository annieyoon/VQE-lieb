# Initialization Parameter Usage Guide

## Overview

The `build_ansatz` function now supports an `initialization` parameter that controls whether to include the singlet initialization circuit.

## Function Signature

```python
def build_ansatz(
    p_layers,
    n,
    nn_edges,
    nnn_edges,
    mixer_layers,
    pairs=None,
    return_init=False,
    initialization=True,  # NEW PARAMETER
):
```

## Parameters

- **initialization** (bool, default=True): 
  - If `True`: Include singlet initialization circuit (default behavior)
  - If `False`: Return empty initialization circuit (no gates)

## Usage Examples

### Example 1: With Initialization (Default)

```python
from kmh_j1j2_lieb_minimal import build_ansatz, lieb_L1, find_NNN_pairs, custom_vbs_pairing

pos, edges = lieb_L1()
nn_edges = edges
nnn_edges, _ = find_NNN_pairs(edges)
pairs = custom_vbs_pairing('L=1')

# Build ansatz WITH singlet initialization
ans_parametric, init_circuit = build_ansatz(
    p_layers=2,
    n=len(pos),
    nn_edges=nn_edges,
    nnn_edges=nnn_edges,
    mixer_layers=[],
    pairs=pairs,
    return_init=True,
    initialization=True  # or omit (default is True)
)

# init_circuit will contain singlet preparation gates
full_circuit = init_circuit.compose(ans_parametric)
```

### Example 2: Without Initialization

```python
# Build ansatz WITHOUT singlet initialization
ans_parametric, init_circuit = build_ansatz(
    p_layers=2,
    n=len(pos),
    nn_edges=nn_edges,
    nnn_edges=nnn_edges,
    mixer_layers=[],
    pairs=pairs,
    return_init=True,
    initialization=False  # Skip initialization
)

# init_circuit will be empty (no gates)
# You can still compose it, but it won't add any gates
full_circuit = init_circuit.compose(ans_parametric)
```

## Behavior

### When `initialization=True` (default):
- Returns singlet initialization circuit with gates: H, CX, X, Z
- Circuit name: `"Init(singlet)"`
- Circuit depth: > 0 (has gates)

### When `initialization=False`:
- Returns empty initialization circuit
- Circuit name: `"Init(empty)"`
- Circuit depth: 0 (no gates)

## Backward Compatibility

All existing code continues to work without modification because:
- The default value is `initialization=True`
- This preserves the original behavior

## Test Script

Run the test script to see the difference:

```bash
cd kmh_lieb_module
python test_initialization_parameter.py
```

## Modified Files

1. `kmh_lieb_module/kmh_j1j2_lieb.py` - Main implementation
2. `kmh_lieb_module/kmh_j1j2_lieb_minimal.py` - Minimal version

