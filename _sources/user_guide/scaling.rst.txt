Scaling
=======

Scaling adjusts the numerical range of data before training. Phlower keeps
the scaling configuration separate from the network definition so that the
same fitted transformation can be used for training, validation, and prediction.

Fitting and Transformation
--------------------------

Fitting estimates statistics, such as a standard deviation, from data.
Transformation applies those statistics to arrays; inverse transformation
returns values to their original scale.

Fit scalers on training data only, then reuse them for validation and test
data. Refitting on those datasets would let their statistics influence the
training workflow. Scaler statistics are preprocessing state, not parameters
updated by the model's optimizer.

Configuring Variables
---------------------

The ``scaling.variable_name_to_scalers`` mapping assigns a scaler to each
variable. You can include this settings in the same YAML file as the network configuration
or in a separate file.

.. code-block:: yaml

   scaling:
     variable_name_to_scalers:
       initial_u:
         method: std_scale
       final_u:
         same_as: initial_u
         join_fitting: false
       adjacency:
         method: identity

The names identify data variables, such as ``initial_u.npy`` in each sample
directory. They are not module names from the network configuration.

Common methods include:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Method
     - Behavior with default parameters
   * - ``identity``
     - Leaves values unchanged.
   * - ``std_scale``
     - Divides by the fitted standard deviation without subtracting the mean.
   * - ``standardize``
     - Subtracts the fitted mean and divides by the fitted standard deviation.

Method-specific options belong in ``parameters``. A scaler's ``method`` is
required unless the entry uses ``same_as``.

Sharing a Scaler
----------------

``same_as`` applies another variable's scaler rather than fitting an independent
one. In the example, ``initial_u`` and ``final_u`` use identical statistics,
which is useful when inputs and targets represent the same physical quantity.

For an entry using ``same_as``, ``join_fitting`` defaults to ``false``:
the variable is transformed but does not contribute to fitting. Set it to
``true`` to include that variable's training values in the shared statistics.
For the entry defining ``method``, ``join_fitting`` must remain ``true``.
Point ``same_as`` directly to the entry defining the scaler's method.

Component-wise Scaling
-----------------------

By default, ``component_wise: false`` fits shared statistics over the array's
values. Set ``component_wise: true`` to fit separate statistics along a selected
component axis. ``component_axis`` defaults to ``-1`` and accepts negative axis
indices only.

For shape ``(n, d0, f)``, ``component_axis: -1`` selects the feature axis;
``component_axis: -2`` selects the component axis ``d0``. A non-default
``component_axis`` requires ``component_wise: true``.

For vector and tensor quantities, independently scaling spatial components can
change their geometric relationships. Choose the axis and scaling method to
match the tensor's meaning; see :doc:`phlower_tensor` for axis conventions.

Using and Saving Fitted Scalers
-------------------------------

``PhlowerScalingSetting`` describes the configuration, while
``PhlowerScalingService`` fits and applies the scalers. For the following code,
prepare ``interim/train_0`` and ``interim/validation_0``, each containing
``initial_u.npy``, ``final_u.npy``, and ``adjacency.npy``.

.. code-block:: python

   from pathlib import Path
   from phlower.services.preprocessing import PhlowerScalingService
   from phlower.settings import PhlowerSetting

   setting = PhlowerSetting.read_yaml("scaling.yml")
   scaler = PhlowerScalingService.from_setting(setting)

   scaler.fit_transform_all(
       interim_data_directories=[Path("interim/train_0")],
       output_base_directory=Path("preprocessed"),
       max_process=1,
   )
   scaler.transform(
       targets=[Path("interim/validation_0")],
       output_base_directory=Path("preprocessed"),
       max_process=1,
   )

``fit_transform_all()`` writes the transformed training arrays and saves the
fitted configuration as ``preprocessed/preprocess.yml``. ``transform()`` writes
the validation arrays using the existing statistics. Each sample retains its
directory name under ``preprocessed``.

Reload the saved scalers without refitting to process new data or restore
predictions to the original scale:

.. code-block:: python

   import numpy as np

   restored_scaler = PhlowerScalingService.from_yaml(
       "preprocessed/preprocess.yml"
   )
   scaled_values = np.load("preprocessed/validation_0/final_u.npy")
   original_values = restored_scaler.inverse_transform({"final_u": scaled_values})
   print(original_values["final_u"].to_numpy())

Scaling configuration does not declare physical dimensions or axis semantics.
Those belong to the data configuration and tensors; selecting ``std_scale``
alone does not declare a variable dimensionless.

See :doc:`models` for the overall configuration structure,
:doc:`../reference/settings` for setting fields, and
:doc:`../reference/services` for the scaling service API.
