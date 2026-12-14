Installation
============

gracetbox is installed in a `conda <https://conda-forge.org/download/>`_
environment: some of its dependencies, such as ``lenapy`` and ``pyshtools``,
are distributed through conda-forge.

From the source repository
--------------------------

.. code-block:: bash

   git clone https://github.com/LMGauer/gracetbox.git
   cd gracetbox
   conda env create -f environment.yml
   conda activate gracetbox
   python -m pip install --no-deps .

``environment.yml`` installs every required dependency from conda-forge; pip
only installs gracetbox itself. Use ``python -m pip install --no-deps -e .``
instead for an editable (development) install.

Check the installation:

.. code-block:: bash

   python -c "import gracetbox; print(gracetbox.__version__)"

Optional features
-----------------

Some features need extra packages, all available on conda-forge:

.. list-table::
   :header-rows: 1

   * - Feature
     - Packages
   * - Map plotting (:func:`gracetbox.plot.plot_map`)
     - ``cartopy`` and/or ``pygmt``
   * - Download from PO.DAAC (:func:`gracetbox.utils.download_data`)
     - ``podaac-data-subscriber``
   * - PyTorch M-SSA backends (``torch_cpu``, ``torch_gpu``)
     - ``pytorch`` (see :doc:`configuration`)

.. code-block:: bash

   conda install -c conda-forge cartopy pygmt podaac-data-subscriber

The legacy ``pymssa`` backend is installed with
``python -m pip install "pymssa @ git+https://github.com/LMGauer/pymssa.git"``.

Development environment
-----------------------

``environment-dev.yaml`` pins the versions used for development and adds
the test, lint and documentation tools:

.. code-block:: bash

   conda env create -f environment-dev.yaml
   conda activate gracetbox-dev
   python -m pip install --no-deps -e .
   pytest tests/
   ruff check gracetbox tests
   sphinx-build -b html doc doc/_build/html

Conda package
-------------

``conda/recipe.yaml`` builds a conda package with
`rattler-build <https://rattler.build>`_:

.. code-block:: bash

   PACKAGE_VERSION=$(cat VERSION) rattler-build build --recipe conda/recipe.yaml
