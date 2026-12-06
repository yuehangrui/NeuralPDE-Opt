# Third-party notices

The project's original contributions are licensed as described in [LICENSE](LICENSE).
This repository also distributes components under their original licenses.
No blanket MIT relicensing of those components is intended.

| Component | Original source | License and supplied source |
|---|---|---|
| DeepXDE-derived PyTorch DeepONet core | `lululxvi/deepxde`, commit `99b6620386d18cefb1549dddb7b7fe468cfad607` | [LGPL-2.1 text](src/neuralpde_book/_payload/third_party/ch03_upstream/deepxde/LICENSE); corresponding originals, modifications and rebuild script are supplied |
| Galerkin Transformer core | `scaomath/galerkin-transformer`, commit `f9e7d6abc24e958b1165f48b22625c5bab688043` | [MIT text](src/neuralpde_book/_payload/third_party/ch03_upstream/galerkin-transformer/LICENSE); original copyright and source retained |

The detailed [component notice](src/neuralpde_book/_payload/third_party/ch03_upstream/NOTICE.md)
describes extraction, modifications, authors and paper references. The adjacent
`SOURCE_MANIFEST.json` identifies the original and ported bytes; `build_ports.py`
rebuilds the extracted files without training. These components remain editable
source files, not opaque embedded libraries.

Other project modules retain their attribution to the original project and
`ocpde_dl` teaching code in source docstrings and origin records. Attribution to a
paper describes the algorithm and does not claim that the paper's authors
endorse this implementation or its empirical results.

Python, NumPy, SciPy, PyTorch, Matplotlib and threadpoolctl are external
dependencies and retain their own licenses. Their binary distributions are not
bundled in this source package. Book PDFs, external datasets and model weights
are not covered by a new blanket license grant here and are not part of this
release's source/wheel/sdist artifacts.
