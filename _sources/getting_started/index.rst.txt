Getting Started
===============

Phlower extends PyTorch with physical dimensions, meaningful tensor shapes,
and configurable models for physics problems. This guide assumes basic
familiarity with Python and PyTorch.

Installation
------------

Python 3.11 or newer is required. If PyTorch is already installed, run:

.. code-block:: bash

   python -m pip install phlower

To install Phlower together with PyTorch for CPU use, run:

.. code-block:: bash

   python -m pip install "phlower[cpu]"

The ``phlower_tensor`` package is included as a dependency.


Create a PhlowerTensor
----------------------

A ``PhlowerTensor`` wraps tensor values with physical dimensions and shape
metadata. Here, ``n`` denotes nodes and ``f`` denotes features:

.. code-block:: python

   import torch
   from phlower_tensor import phlower_tensor

   velocity = phlower_tensor(
       torch.ones(5, 1),
       dimension={"L": 1, "T": -1},
       pattern="n f",
   )

   print(velocity.shape)                        # torch.Size([5, 1])
   print(velocity.shape_pattern.get_pattern())  # n f
   print(velocity.dimension)                    # PhlowerDimensionTensor(T: -1.0, L: 1.0, M: 0.0, I: 0.0, Theta: 0.0, N: 0.0, J: 0.0)

``L`` and ``T`` represent length and time. Multiplication and division combine
physical dimensions; addition requires compatible dimensions.

.. code-block:: python

   displacement = velocity * phlower_tensor(2.0, dimension={"T": 1})
   print(displacement.to_tensor())  # Five rows containing 2.0
   print(displacement.dimension)    # PhlowerDimensionTensor(T: 0.0, L: 1.0, M: 0.0, I: 0.0, Theta: 0.0, N: 0.0, J: 0.0)

Run a Minimal Model
-------------------

Core modules receive a collection of named tensors. This MLP maps two input
features to one output feature at each node:

.. code-block:: python

   from phlower import nn
   from phlower_tensor.collections import phlower_tensor_collection

   inputs = phlower_tensor_collection({
       "x": phlower_tensor(torch.ones(5, 2)),
   })
   model = nn.MLP(nodes=[2, 8, 1], activations=["relu", "identity"])
   output = model(inputs)
   print(output.shape)  # torch.Size([5, 1])


Next Steps
----------

* Read :doc:`../user_guide/phlower_tensor` for physical dimensions and axis conventions.
* Read :doc:`../user_guide/models` for model configuration.
* Follow :doc:`../tutorials/index` for YAML models, scaling, training, and prediction.
* Browse :doc:`../reference/index` for API details.
