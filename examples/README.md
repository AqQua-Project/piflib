# Examples

This folder contains example files used to build and illustrate the documentation for the project.

`notebook/` holds a Jupyter notebook that converts two public image sets (an EcoTaxa export and a plain zip of class folders) to PIF and trains a small PyTorch classifier on the result. It is not part of the documentation build. To run it, execute this in the `piflib` directory:

```bash
uv run --group notebook jupyter lab examples/notebook/plankton_classifier.ipynb
```
