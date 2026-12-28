User Guide
==========

Phlower combines physical data, configurable neural networks, and services
for preprocessing, training, and prediction. This guide explains how these
parts fit together and how to configure and use them. For installation and a runnable example, start with
:doc:`../getting_started/index`.

Topics in This Guide
--------------------

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Topic
     - Question it answers
     - Role in Phlower
   * - :doc:`phlower_tensor`
     - What does this data represent?
     - Associates tensor values with physical dimensions and axis meanings,
       such as time, nodes, components, and features.
   * - :doc:`scaling`
     - How should numerical values be scaled?
     - Configures preprocessing and reuses fitted statistics to transform
       data and restore predictions to their original scale.
   * - :doc:`models`
     - What computation should run?
     - Defines modules, their connections, and the named tensors passed
       between them; settings are used to build an executable PyTorch model.

A Typical Workflow
------------------

1. **Describe the data.** Identify input variables, target variables, and
   supporting data such as graph operators. Specify their physical dimensions
   and layouts so that arrays can be interpreted as ``PhlowerTensor`` objects.
2. **Prepare numerical scales.** Fit scalers on training arrays and apply the
   same transformations to validation and test arrays. Keep the fitted scaler
   state for later prediction and inverse transformation.
3. **Build and train the network.** Connect modules through named inputs and
   outputs. The training service loads prepared data and updates the model's
   weights using the configured optimizer and loss.
4. **Predict and interpret results.** Run the trained model on new data
   prepared in the same way, and apply inverse scaling when results are needed
   in the original numerical scale.

``PhlowerSetting`` brings this workflow together through its ``model``,
``data``, ``scaling``, ``training``, and ``prediction`` sections. These sections
configure different parts of the workflow; a direct model forward calculation
does not require all of them.


Where to Start
--------------

Read **PhlowerTensor** first for the data conventions, then **Scaling** for
preprocessing, and **Models** for network structure and configuration.
For a complete executable workflow, continue to :doc:`../tutorials/index`.

.. toctree::
   :maxdepth: 1

   phlower_tensor
   scaling
   models
   advanced/index
