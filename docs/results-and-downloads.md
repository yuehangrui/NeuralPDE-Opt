# Results and downloads

This repository distributes source, data generators and experiment protocols. It does not bundle training datasets or trained model weights. A fresh installation can run the CPU demo without historical assets.

## Current release candidate

Version **1.1.0rc1** is a publication-preparation release. The extension registry contains 18 variants and 69 method/seed cases, whose current-source formal training and scientific acceptance remain pending. Do not interpret the registry, demo, regression fixtures or incoming author-side results as 69 newly completed experiments.

No current-source trained-model download is advertised. Any future model/results archive must name its source release, payload identity, configurations, seeds, data identities and acceptance evidence. A Git tag alone is insufficient to reinterpret an older model as a new-source result.

## Historical public assets

The repository's [historical v1.0.1 release](https://github.com/yuehangrui/NeuralPDE-Opt/releases/tag/v1.0.1) and [release list](https://github.com/yuehangrui/NeuralPDE-Opt/releases) are external publication records. Inspect the asset manifests and their recorded source identities before reuse. These links do not advertise v1.0.1 weights as models trained by 1.1.0rc1, nor establish that every later supplement is included in those assets.

The historical mainline records 156 neural training configurations and eight FEM solves. The accepted Chapter 2 obstacle supplement records six final models and three tau follow-ups separately, including retained failed/continued stages. Availability and contents of each external archive must be checked against that archive's own inventory.

The source package omits the historical `results/` trees. Detailed guides therefore identify their paths for orientation rather than linking to nonexistent local files:

| Historical report path inside its own result workspace | Subject |
|---|---|
| `results/ch04/unified_delivery_v1/summary.md` | Chapter 4 retained baseline delivery |
| `results/ch04/nonlinear_depth_v1/summary.md` | Chapter 4 retained nonlinear-depth study |
| `results/ch05/unified_delivery_v1/summary.md` | Chapter 5 retained constrained-control delivery |

These paths are not promises that a particular public archive contains each report. Preserve a downloaded archive's README, manifest and result identity together.

## Before loading a model

Check the archive's checksum and inventory, recorded code/payload identity, model constructor/configuration, input normalization, data split and device/dtype requirements. Read its native recovery policy. Inference compatibility is finite; optimizer continuation is a stronger requirement.

The current [checkpoint compatibility map](../src/neuralpde_book/_payload/CHECKPOINT_COMPATIBILITY.json) only authorizes the reviewed identities and uses stated there. It is not a general converter for arbitrary external checkpoints.

Keep downloaded historical assets outside a fresh current-source experiment workspace. Preserve them unchanged and write new diagnostic evidence into a separate output directory. The retained Chapter 3 diagnostics command is designed for that separation; its [protocol](../src/neuralpde_book/_payload/docs/CH03_ADDITIONS.md) explains the required assets and scope.

## Reporting a new result

Include the source/release identifier, payload hash, environment/device, native configuration, seed, train/validation/test identities, selection rule, actual optimizer work and independent audit. Report failed criteria alongside passing ones. Keep scientific accuracy, software validation, artifact integrity and exact-resume support as separate fields.
