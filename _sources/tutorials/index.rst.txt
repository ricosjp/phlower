Tutorials
=========

These tutorials introduce Phlower through executable examples, from tensor
operations to a complete training and prediction workflow. Follow them in the
order below, or choose the topic you need.

Before You Start
----------------

Install Phlower by following :doc:`../getting_started/index`. Basic familiarity
with Python and PyTorch is assumed.

When running the scripts from the repository, use ``tutorials/basic_usages``
as the working directory so that relative paths to ``sample_data`` resolve
correctly. The examples write generated files under ``images`` or ``out``;
the third tutorial recreates ``out`` each time it runs.

Choose a Tutorial
-----------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Tutorial
     - What you will learn
   * - 1. :doc:`basic_usages/01_phlower_tensor_basic`
     - Create tensors with physical dimensions, perform arithmetic, and see
       how incompatible dimensions are handled.
   * - 2. :doc:`basic_usages/02_model_definition_by_yaml_file`
     - Load a YAML model definition, resolve its connections, construct a
       network, and visualize its structure.
   * - 3. :doc:`basic_usages/03_high_level_api_for_scaling_training_and_prediction`
     - Generate sample data, fit and apply scalers, train a model, and run
       prediction using the high-level services.

For explanations of the data conventions and configuration options used in
these examples, see the :doc:`../user_guide/index`. For individual classes and
methods, see the :doc:`../reference/index`.

Tutorial Gallery
----------------

The gallery contains the examples with their code and execution output.

.. toctree::
   :maxdepth: 1

   basic_usages/index
