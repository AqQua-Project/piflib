============
Installation
============

PIFlib is not available from a public package index. Install a release from its
`GitHub repository <https://github.com/AqQua-Project/piflib>`_; the releases are its
`tags <https://github.com/AqQua-Project/piflib/tags>`_ ``vX.Y.Z``.

Use `uv <https://docs.astral.sh/uv/>`_; in your project, run:

.. code-block:: bash

   uv add git+https://github.com/AqQua-Project/piflib --tag v0.1.0

Some dependencies of PIFlib are not on PyPI either. uv fetches them from their git
repositories as PIFlib's ``pyproject.toml`` says; pip does not read that and cannot
install PIFlib.

Reading CytoSense ``.cyz`` files needs the optional extra ``cyz``:
``uv add "piflib[cyz] @ git+https://github.com/AqQua-Project/piflib" --tag v0.1.0``.

For development, clone the repository and install it there:

.. code-block:: bash

   git clone https://github.com/AqQua-Project/piflib
   cd piflib
   uv sync

This installs the project and its dependencies in the local uv environment.

Verify the installation with:

.. code-block:: bash

   uv run python -c "import piflib"
