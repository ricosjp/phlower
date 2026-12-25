.. _time-series:

Working with Time-Series Data
=============================

Phlower provides several tools for time-series data handling.
In this guide, we describe how to mark data as time series, use sliding windows,
and configure group time iteration for time-dependent calculations.

The YAML examples below are configuration fragments. See :doc:`../models`
for network configuration and :doc:`../scaling` for scaling settings.

Time-Series Data
----------------

Set ``is_time_series: true`` on time-dependent entries in ``model.inputs``
and ``model.labels``. The first array axis is time; for example, a scalar
nodal field has shape ``(n_times, n_nodes, n_features)``. Non-time-series
inputs, such as fixed geometry, can be used alongside these arrays.

.. code-block:: yaml

   model:
     inputs:
        - name: u
         is_time_series: true
         members:
           - name: nodal_u  # Time-series data.
             n_last_dim: 1

        - name: sliced_u
          is_time_series: true
          time_slice: [0, 2]  # Select the first two time steps.
          members:
            - name: nodal_u
                n_last_dim: 1

        - name: points
          is_time_series: false

     labels:
       - name: du
         is_time_series: true
         members:
           - name: nodal_du  # TIme-series label data.
             n_last_dim: 1


An optional ``time_slice`` uses Python slice notation as
``[start, stop, step]``; the step can be omitted. For example,
``time_slice: [0, 2]`` selects the first two time steps.


Sliding Windows
---------------

Sliding windows divide time-series inputs and labels into fixed-length chunks
for training, validation, and prediction. Chunks may overlap depending on the stride.

Parameters for sliding windows include:

* ``offset`` is the first window's start,
* ``size`` is its number of time steps
* ``stride`` is the distance between successive starts. 

Window :math:`i` selects
``offset + i * stride : offset + i * stride + size``.
Please note that incomplete final windows are discarded.


.. figure:: ../../_static/images/time_sliding_window.png
   :alt: Example of a sliding window over time-series data (offset=1, size=3, stride=1)
   :width: 600px
   :align: center

   Example of a sliding window (offset=1, size=3, stride=1)


Example of setting is shown below:

.. code-block:: yaml

   training:
     time_series_sliding:
       training_window_settings:
         is_active: true
         inputs: {offset: 1, size: 3, stride: 1}
         labels: {offset: 1, size: 3, stride: 1}
       validation_same_as_training: true

   prediction:
     selection_mode: best
     time_series_sliding:
       is_active: true
       inputs: {offset: 1, size: 3, stride: 1}
       labels: {offset: 1, size: 3, stride: 1}


Training and validation use separate window settings by default. Set
``validation_window_settings`` explicitly, or use
``validation_same_as_training: true`` as above. Prediction has its own
``prediction.time_series_sliding`` setting. Sliding windows are inactive
by default in all three stages.


By default, windows are processed in sequence within each batch. For training,
``treat_as_samples: true`` instead makes each window a dataset sample.
This option is not supported for prediction. Prediction outputs from successive
windows are concatenated in window order; overlapping times are not averaged.


Group Time Iteration
--------------------

Set ``time_series_length`` on a ``GROUP`` to run its network repeatedly:

* Omitted or ``0``: no time iteration; the group processes its inputs once.
* A positive integer: run the specified number of time steps.
* ``-1``: use the input time-series length. Without a time axis, run once.

At each step, the group takes a snapshot of its inputs. From the second step
onward, the preceding outputs overwrite matching input keys. To carry a state
forward, expose the same key as both an input and an output. Other inputs
continue to come from the supplied data at the current step. Results are
stacked along a time axis.

The following group predicts the next state directly:

.. code-block:: yaml

   model:
     network:
       nn_type: GROUP
       name: time_stepper
       time_series_length: -1
       inputs:
         - name: u  # Initial state, then the preceding output.
           n_last_dim: 1
       outputs:
         - name: u
           n_last_dim: 1
       modules:
         - nn_type: MLP
           name: step
           input_keys: [u]
           output_key: u
           nn_parameters:
             nodes: [-1, 16, 1]
             activations: [tanh, identity]


This time loop is distinct from the convergence iterations described in
:doc:`iterative_solvers`. It passes output values directly to the next step;
it does not add increments or convert between state and increment scalers.


Prediction Rollout
------------------

Rollout applies a one-step model repeatedly during prediction. 
It is useful for predicting the evolution of a system over multiple time steps.

For example, the model predicts the next state increment :math:`\Delta u_k`
given the current state :math:`u_k`.
Then, this rollout feature updates the state according to the predicted increment at each step.

.. math::

   u_{k+1} = u_k + \Delta u_k.

The first input state initializes the sequence. Later states come from
predictions rather than subsequent state values in the dataset. Other inputs
are taken from their current time step, or reused if they have no time axis.

For the ``u`` and ``du`` data definitions above, configure a one-step network
that outputs ``du``, together with the following scaling and prediction settings:

.. code-block:: yaml

   scaling:
     variable_name_to_scalers:
       nodal_u: standardize  # State scaler.
       nodal_du: std_scale   # Increment scaler.

   prediction:
     selection_mode: best
     time_series_sliding:
       is_active: false
     rollout:
       variables:
         - state_variable: u
           increment_variable: du
       n_steps: 20  # Number of predicted updates.



If ``n_steps`` is omitted, the state input's time length determines the number
of updates. Set it explicitly when supplying only an initial state without
a time axis.

``prediction.output_to_scaler_name`` maps output names to scaler names for
inverse transformation when the mapping cannot be inferred from
``model.labels``. Mappings inferred from labels take precedence. Rollout uses
this mapping to convert predicted increments back to the original data units.


Precautions
-----------

* Sliding windows and rollout cannot be enabled together during prediction.
* Each rollout state must be a model input with exactly one data member and
  must not be a network output. Its increment must be a network output with
  the same shape. State names and increment names must each be unique.
