Configuration and performance
=============================

Environment variables
---------------------

Some behaviours can be set globally with environment variables, all prefixed
with ``GRACETBOX_``.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Variable
     - Effect
   * - ``GRACETBOX_UNCERTAINTY_METHOD``
     - Uncertainty propagation used by DDK filtering and SH → grid
       conversion: ``mc`` (Monte Carlo, accurate and expensive), ``approx``
       (first-order linear approximation, fast) or ``none`` (disabled).
   * - ``GRACETBOX_N_MC``
     - Number of Monte Carlo realisations.
   * - ``GRACETBOX_MAX_CPUS``
     - Maximum number of worker processes, to avoid CPU oversubscription.
   * - ``GRACETBOX_MSSA_BACKEND``
     - Default M-SSA backend when ``mssa_backend="auto"`` (see below).

For fast development runs:

.. code-block:: bash

   export GRACETBOX_UNCERTAINTY_METHOD=approx
   export GRACETBOX_N_MC=0
   export GRACETBOX_MAX_CPUS=8

Downloaded files and intermediate products are cached in the user cache
directory given by :data:`gracetbox.config.cache_dir`.

M-SSA backends
--------------

The M-SSA filter (:func:`gracetbox.processing.filter.apply_mssa_filter`) and
the M-SSA interpolation (:func:`gracetbox.processing.interp.interp_mssa`)
can run on several backends, selected by a single ``mssa_backend``
parameter:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Backend
     - Description
   * - ``numpy``
     - CPU implementation, always available.
   * - ``torch_cpu``
     - PyTorch on CPU.
   * - ``torch_gpu``
     - PyTorch on a GPU: NVIDIA (CUDA) or AMD (ROCm) builds of PyTorch.
   * - ``pymssa``
     - Legacy implementation based on the optional ``pymssa`` package.
   * - ``auto``
     - Default: ``torch_gpu`` if a GPU is available, ``numpy`` otherwise.

.. code-block:: python

   from gracetbox.processing.interp import interp_mssa

   interp_mssa(grids, window_size=None, n_components=10, mssa_backend="torch_gpu")

or globally:

.. code-block:: bash

   export GRACETBOX_MSSA_BACKEND=torch_gpu

Installing PyTorch
^^^^^^^^^^^^^^^^^^

Install exactly one PyTorch build in the environment. The
``requirements-torch-*.txt`` files of the repository select the CPU or CUDA
package index:

.. code-block:: bash

   # CPU only (also suitable for ARM64 boards such as the Raspberry Pi)
   python -m pip install -r requirements-torch-cpu.txt

   # NVIDIA GPU (adapt cu124 to the CUDA version supported by the driver)
   python -m pip install -r requirements-torch-cuda.txt

   # AMD GPU, once ROCm is installed on the system
   python -m pip install torch --index-url https://download.pytorch.org/whl/rocm6.3

On NVIDIA systems, a working driver (``nvidia-smi``) is enough: the full CUDA
toolkit is not needed to run PyTorch.

Checking the accelerator
^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   from gracetbox.utils.mssa_backend import get_torch_accelerator_info, select_backend

   print(get_torch_accelerator_info())
   print(select_backend("auto"))

``device="gpu"`` means the Torch ``cuda`` device, which is used by both CUDA
and ROCm builds.
