.. _activation-checkpointing:

Activation checkpointing
========================

Overview
--------

Activation checkpointing reduces activation memory by recomputing intermediate
results during backpropagation, at the cost of additional computation.
It is separate from saving model weights to disk.

See the `PyTorch checkpoint documentation
<https://docs.pytorch.org/docs/2.5/checkpoint.html>`_ for details on recomputation semantics.

Usage
-----

Set ``checkpoint: true`` on a supported module. The default is ``false``.
Supported types are ``MLP``, ``GCN``, ``IsoGCN``, ``EnEquivariantMLP``, and
``TransolverAttention``.

.. code-block:: yaml

    nn_type: MLP
    name: encoder
    input_keys: [x]
    output_key: features
    checkpoint: true
    nn_parameters:
      nodes: [8, 32, 16]
      activations: [tanh, identity]

Checkpointing is bypassed under ``torch.no_grad()`` or when the module has
``no_grad: true``. Evaluation with gradients enabled still uses checkpointing.

Limitations
-----------

* Other module types and subclasses are rejected.
* Modules with registered buffers are rejected when checkpointing executes.
  Custom stateful modifications are not supported.
* Inputs, field tensors, and model parameters must remain valid and unchanged
  until backpropagation completes.
* Only the module's calculation is recomputed; enclosing groups and iteration
  solvers are not checkpointed as a whole.



Notes
----- 

* Phlower uses PyTorch's non-reentrant implementation and preserves random number generator state, including for dropout.
* Forward debug hooks run only on the original forward pass.

