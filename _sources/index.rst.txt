Phlower
=======

Phlower is a PyTorch-based deep learning framework for physics problems.

Key Features
------------

* **Physics-aware tensors**: Work with physical dimensions and meaningful
  tensor axes, and detect incompatible physical dimensions during computation.
* **Configurable networks**: Define and connect neural network modules
  in YAML.
* **Integrated workflows**: Scale data, train models, and run predictions
  through consistent settings and high-level APIs.

Quick Start
-----------

Python 3.11 or newer is required. If PyTorch is already installed, run:

.. code-block:: bash

   python -m pip install phlower

To install Phlower together with PyTorch for CPU use, run:

.. code-block:: bash

   python -m pip install "phlower[cpu]"

The ``phlower_tensor`` package is included as a dependency.


Explore the Documentation
-------------------------

* :doc:`Getting Started <getting_started/index>`: Install Phlower and run a minimal example.
* :doc:`User Guide <user_guide/index>`: Understand tensors, scaling, and model configuration.
* :doc:`Tutorials <tutorials/index>`: Learn through executable examples.
* :doc:`API Reference <reference/index>`: Look up classes, methods, and settings.

.. toctree::
   :maxdepth: 1
   :hidden:

   getting_started/index
   user_guide/index
   tutorials/index
   reference/index
