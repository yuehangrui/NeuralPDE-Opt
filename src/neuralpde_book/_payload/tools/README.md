# Explicit matrix runners (Linux)

These scripts run training only when explicitly invoked. They require completed regression for the exact current source manifest. Source membership and hashes are checked before dispatch. Outputs must be outside the numerical source tree. The sequential and parallel launchers share an exclusive matrix lock; the parallel worker also locks each case.

```sh
python tools/serial_matrix.py --payload /path/to/workspace --output /path/to/new-extension-results
python tools/parallel_matrix.py --payload /path/to/workspace --output /path/to/new-extension-results --cpu-workers 2
```

The registry is the authoritative command/configuration inventory. State ADMM uses the retained L-BFGS neural inner optimizer; the incoming damped Gauss-Newton solver and its training profile are excluded. Six seeds are planned for that L-BFGS branch; the incoming GN-trained models are not accepted as L-BFGS results.

The sequential `--resume` option resumes verification of a recorded completed training hand-off. The parallel runner reuses only source/artifact-bound accepted cases. Neither is an exact optimizer-resume implementation. Existing scientific failure or unowned outputs require diagnosis rather than silent overwrite. Linux `fcntl` is required; these launchers are not Windows-native applications.

No matrix has been formally trained on this merged source. Historical incoming verification records retain their original source identity and are not matrix completion evidence here.
