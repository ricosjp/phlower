Module configuration
====================

Define each module as an entry in ``model.network.modules``. Set
``nn_parameters`` and ``debug_parameters`` alongside ``nn_type`` in that
entry. This example configures an MLP and saves its output for inspection.

.. code-block:: yaml

    model:
      network:
        modules:
          - name: MLP0
            nn_type: MLP
            input_keys: [nodal_initial_u]
            output_key: nodal_last_u
            nn_parameters:
              nodes: [-1, 16, 1]
              activations: [identity, identity]
              bias: false
            debug_parameters:
              dump_forward_tensor: true

nn_parameters
-------------

The module's ``nn_type`` determines which keys you can set. In this MLP,
``nodes`` sets the layer sizes. The first entry, ``-1``, lets phlower infer
the input size. ``activations`` sets the activation for each layer, and
``bias`` controls whether the layers use a bias term.

debug_parameters
----------------

Add this optional mapping to each module you want to inspect. If you omit
it, phlower skips shape checks and tensor dumps for that module.

``output_tensor_shape`` (default: ``null``)
    Check the shape of a single output tensor during the forward pass. The
    number of entries must match the tensor's rank. For example,
    ``[-1, 3, -1]`` requires a three-dimensional tensor with size 3 on the
    second axis. Each ``-1`` accepts any size on that axis. A rank or size
    mismatch raises ``ValueError``.

``dump_forward_tensor`` (default: ``false``)
    Save each output tensor as ``<output_name>.npy`` during training and
    prediction. Validation batches are skipped.

``dump_backward_tensor`` (default: ``false``)
    Save the gradient with respect to each output tensor as
    ``<output_name>_grad_output.npy`` during training. Use this option on
    outputs that track gradients and turn it off for prediction.

During training, phlower writes tensor dumps to ``en_route_tensors/`` in
the training output directory. During prediction, it writes forward dumps
to ``debug_predictions/<timestamp>/en_route_tensors/`` in the model
directory.
