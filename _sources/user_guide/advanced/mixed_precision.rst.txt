.. _mixed-precision:

Mixed precision
===============

Overview
--------

With mixed precision, forward passes run under ``torch.autocast`` in
bfloat16: matrix products and attention run in bfloat16, which is several
times faster than float32 on recent GPUs, while precision-sensitive
operations such as sums, softmax and normalizations stay in float32.
Parameters, gradients and optimizer state stay in float32, and the outputs
of the model are cast back to float32 before the loss is computed.

See the `PyTorch automatic mixed precision documentation
<https://docs.pytorch.org/docs/2.5/amp.html>`_ for the operations that run in
the lower precision.

Usage
-----

Set ``autocast_dtype: bfloat16`` in the training and prediction settings.
The default is ``null`` (float32).

.. code-block:: yaml

    training:
      autocast_dtype: bfloat16
    prediction:
      autocast_dtype: bfloat16

Only bfloat16 is supported. bfloat16 has the exponent range of float32, so
small gradients do not underflow and the loss needs no scaling. float16 would
need a gradient scaler, which phlower does not have.

Running a module in float32
---------------------------

bfloat16 keeps 8 bits of mantissa, about 2 to 3 significant digits. Some
inputs need more, for example raw mesh coordinates. Between 2 m and 4 m,
bfloat16 can only represent values 1.6 cm apart (3.000, 3.016, 3.031, ...),
so mesh points closer than that get the same coordinates. Set
``autocast: false`` on the module that reads such inputs. The default is
``true``.

.. code-block:: yaml

    nn_type: MLP
    name: position_embedding
    input_keys: [position]
    output_key: embedded_position
    autocast: false
    nn_parameters:
      nodes: [3, 64]

Under autocast, the bfloat16 inputs of such a module are cast to float32 and
autocast is disabled inside it, so it runs fully in float32. Without
``autocast_dtype``, the setting has no effect.

Notes
-----

* Activation checkpointing works with mixed precision: the recomputation runs
  under the same autocast state as the original forward pass.
* Prediction outputs are float32, so they can be converted to numpy, which
  has no bfloat16.
