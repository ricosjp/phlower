Advanced Topics
===============

This section is reserved for features that require additional configuration
or involve trade-offs in memory, computation, and numerical behavior.
Start with :doc:`../phlower_tensor`, :doc:`../scaling`, and :doc:`../models`
for the basic data and model conventions.

Planned Topics
--------------

The following pages are placeholders; their explanations and examples will
be added separately.

* :doc:`Activation Checkpointing <activation_checkpointing>`: Reduce activation memory by recomputing
  module calculations during backpropagation, with additional computation
  and restrictions on supported modules.
* :doc:`Iterative Solvers <iterative_solvers>`: Configure repeated group calculations, residuals,
  and convergence criteria for iterative solution methods.
* :doc:`Working with Time-Series Data <time_series>`: Configure time-series windows, time iteration,
  and prediction that feeds outputs back into subsequent steps.
* :doc:`Mixed Precision <mixed_precision>`: Run forward passes in bfloat16
  for speed, keeping selected modules in float32.

.. toctree::
   :maxdepth: 1
   :hidden:

   Activation Checkpointing <activation_checkpointing>
   Iterative Solvers <iterative_solvers>
   Working with Time-Series Data <time_series>
   Mixed Precision <mixed_precision>
