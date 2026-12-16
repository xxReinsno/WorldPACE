# Preparing RoboTwin episodes

Supply one NumPy archive per episode. Store `rgb` as uint8 RGB in time-major order at 15 Hz. Official frames are 480 × 640 and guided frames are 240 × 320. For T frames supply `actions` of shape (T−1, 14), with absolute joint targets taking frame t to frame t+1. Use at least 23 frames. Keep an episode in only one split. Use the selected training prefixes for failed guided runs and retain complete held-out episodes.

Example index with paths relative to the JSON file:

```json
[
  {"id": 1, "file": "demo1.npz", "source": "official", "split": "train", "task": "Adjust the bottle"},
  {"id": 2, "file": "demo2.npz", "source": "official", "split": "val", "task": "Adjust the bottle"},
  {"id": 3, "file": "demo3.npz", "source": "official", "split": "test", "task": "Adjust the bottle"},
  {"id": 4, "file": "guided4.npz", "source": "qgf", "split": "train", "task": "Adjust the bottle", "seed": 4, "weight": -0.2, "success": false},
  {"id": 5, "file": "guided5.npz", "source": "qgf", "split": "val", "task": "Adjust the bottle", "seed": 5, "weight": -0.1, "success": true}
]
```

Use `python scripts/prepare_data.py episodes.json` in the activated environment. The writer produces official H.264 videos, joint targets and a manifest, plus guided HDF5 files and a manifest. It computes the 1st and 99th percentiles only on official training transitions. Both loaders use those values. The H.264 conversion is lossy. For existing native data, place your original official manifest and actions.npy under datasets/official and guided manifest under datasets/qgf, with correct absolute roots. Skip the packer in that case.

The five rows illustrate the schema. Published scores require the corresponding original splits, data and benchmark protocol.
