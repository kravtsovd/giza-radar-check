# King's Chamber checks

Run these commands from the repository root with Python 3.12, NumPy 2.0.2 and SciPy 1.13.1.
Use a normal path without the words blind, validation or sealed in its components.
The verifier rejects those folder names to avoid opening answers from a different test.

```sh
python3 tools/check_public.py
python3 tools/check_replay.py
```

The second command first checks all six scenes. It checks the transfer ranks and three long-scene tracks.
It then checks the effects of moving the reference points and changing their angles.
It writes fresh results to a temporary folder. These checks start from measured displacements.

[Here is the design](king_protocol.md), [the scene list](king_inputs.json) and [the result](king_results.md).
See the [project guide](../../REPLICATION.md) for larger computations.
The chamber's plan location and the height of the best peak are separate tests.

