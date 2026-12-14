Models
======

Phlower separates a model's configuration from the PyTorch modules that run
it. Settings describe the network and its data flow; runtime modules hold
trainable parameters and perform tensor operations.

Modules and Groups
------------------

A core module, such as ``MLP`` or ``GCN``, performs a tensor operation.
A group connects modules into a directed acyclic graph (DAG) and exposes named
inputs and outputs. Groups can contain other groups, allowing a larger network
to be assembled from smaller parts.

In a configured network, Phlower wraps core modules to handle input selection,
output naming, and other common options. ``PhlowerGroupModule`` executes the
connected network and returns a collection of named output tensors.

Named Data and Connections
--------------------------

Module names identify processing steps; tensor keys identify the data passed
between them. These names serve different purposes:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Setting
     - Meaning
   * - ``nn_type``
     - Module type, such as ``MLP``, or ``GROUP`` for a group.
   * - ``name``
     - Module identifier, unique within its group.
   * - ``input_keys``
     - Names of tensors selected from the incoming data.
   * - ``output_key``
     - Name assigned to the module's output tensor.
   * - ``destinations``
     - Names of modules that receive this module's output.
   * - ``nn_parameters``
     - Module-specific configuration, such as MLP layer sizes.

Matching tensor keys alone does not create a connection: use ``destinations``
to connect processing steps. Execution follows the graph rather than the order
of entries in the YAML list.

A Minimal Network Configuration
--------------------------------

Save the following as ``model.yml``. The network maps feature vector ``x``
to an output feature ``y`` through an encoder and a decoder:

.. code-block:: yaml

   model:
     inputs:
       - name: x
     labels:
       - name: y
     network:
       nn_type: GROUP
       name: example
       inputs:
         - name: x
           n_last_dim: 2
       outputs:
         - name: y
           n_last_dim: 1
       modules:
         - nn_type: MLP
           name: encoder
           input_keys: [x]
           output_key: hidden
           destinations: [decoder]
           nn_parameters:
             nodes: [-1, 8]
             activations: [relu]
         - nn_type: MLP
           name: decoder
           input_keys: [hidden]
           output_key: y
           nn_parameters:
             nodes: [-1, 1]
             activations: [identity]

The data flow is ``x -> encoder -> hidden -> decoder -> y``.
``model.inputs`` and ``model.labels`` describe input and target data for the
high-level services. ``network.inputs`` and ``network.outputs`` describe the
group's interface. Labels are not arguments to the forward calculation.

``n_last_dim`` specifies the feature count on the last tensor axis. Likewise,
MLP ``nodes`` lists feature widths, not mesh node counts. An initial ``-1``
requests inference of the input feature width from the connected data.

From Settings to an Executable Model
------------------------------------

Read the configuration, resolve its connections, and construct the model:

.. code-block:: python

   import torch
   from phlower.nn import PhlowerGroupModule
   from phlower.settings import PhlowerSetting
   from phlower_tensor import SimulationField, phlower_tensor
   from phlower_tensor.collections import phlower_tensor_collection

   setting = PhlowerSetting.read_yaml("model.yml")
   setting.model.resolve()
   model = PhlowerGroupModule.from_setting(setting.model.network)

   inputs = phlower_tensor_collection({
       "x": phlower_tensor(torch.ones(5, 2)),
   })
   outputs = model(inputs, field_data=SimulationField({}))
   print(outputs["y"].shape)  # torch.Size([5, 1])

``field_data`` holds supporting data, such as graph operators. It is empty in
this example because the MLP modules do not need it.

``PhlowerSetting`` contains the overall configuration.
``PhlowerModelSetting`` describes model data and the network;
``GroupModuleSetting`` and ``ModuleSetting`` describe groups and individual
modules. These settings can also be constructed from Python dictionaries using
``PhlowerSetting.read_dictionary()``.

Configuration values in ``nn_parameters`` are not learned weights. The runtime
model creates and owns the PyTorch parameters optimized during training.

Validation and Tensor Compatibility
-----------------------------------

Loading settings validates their fields. Calling ``setting.model.resolve()``
then checks graph connections, required tensor keys, and feature widths,
including inferred input widths. It also rejects cycles in the module graph.

This does not validate every tensor axis or physical dimension: the settings
do not contain the actual input tensors. At execution time, tensors must also
meet the requirements of each operation. See :doc:`phlower_tensor` for axis
semantics and physical dimensions, and :doc:`../reference/nn` for individual
module requirements.

Related Workflow Settings
-------------------------

The same top-level ``PhlowerSetting`` can include ``data``, ``scaling``,
``training``, and ``prediction`` sections. These control data access,
preprocessing, optimization, and prediction workflows; they are not required
for the direct forward calculation above.

See :doc:`../tutorials/index` for complete workflows and
:doc:`../reference/settings` for configuration fields. Module references,
reusable groups, and iteration solvers are additional options for more complex
networks; they are not needed for this example.
