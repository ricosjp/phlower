.. _iterative-solvers:

Iterative Solvers
=================

Overview
--------

An iterative solver repeatedly evaluates a group to update selected tensors.
It runs inside the model's forward calculation, rather than updating model
weights like a training optimizer. Solver iterations are also separate from
advancing physical time steps.


Usage
-----

Minimal Example
^^^^^^^^^^^^^^^

Set ``solver_type`` and ``solver_parameters`` on a group. Every name in
``update_keys`` must appear in both the group's inputs and outputs.

This group performs the fixed-point iteration ``u_next = 0.5 * u``. Starting
from a nonzero input, repeated updates approach zero:

.. code-block:: yaml

   nn_type: GROUP
   name: fixed_point
   inputs:
     - name: u
       n_last_dim: 1
   outputs:
     - name: u
       n_last_dim: 1
   solver_type: simple
   solver_parameters:
     update_keys: [u]
     convergence_threshold: 0.000001
     max_iterations: 100
   modules:
     - nn_type: Identity
       name: update
       input_keys: [u]
       output_key: u
       coeff: 0.5

Here, ``Identity`` passes the input through and ``coeff`` scales its output.
The group computes each candidate value; the solver feeds that value back as
the next ``u``. Supply the initial ``u`` when calling the group. For constructing
and running groups from settings, see :doc:`../models`.

Choosing a Solver
^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - ``solver_type``
     - Method
   * - ``none``
     - Evaluates the group once; this is the default.
   * - ``simple``
     - Fixed-point iteration using the group's output directly.
   * - ``bb``
     - Barzilai-Borwein updates.
   * - ``broyden``
     - Limited-memory Broyden updates.
   * - ``anderson``
     - Anderson acceleration of the fixed-point iteration.
   * - ``newton``
     - Jacobian-free Newton-Krylov method.
   * - ``cg`` / ``bicgstab``
     - Conjugate gradient / BiCGStab methods for linear systems.

These methods require different problem formulations and settings. Changing
``solver_type`` alone does not make the example suitable for every solver.
In particular, ``operator_keys`` and ``is_steady_problem`` affect the residual
formulation used by residual-based methods.


Problem Formulation and Notation
--------------------------------

The following notation describes one invocation of a group solver:

* :math:`k` is the solver iteration index, not a physical time index.
* :math:`u_k` denotes the tensors selected by ``update_keys``.
* :math:`u_{\mathrm{init}}` denotes their initial values, held fixed during
  this invocation.
* :math:`G(u_k)` denotes one evaluation of the group's modules with the
  current values. Other inputs and field data are omitted from the notation.
* :math:`G_U(u_k)` denotes the group outputs selected by ``update_keys``.
* :math:`G_O(u_k)` denotes the group outputs selected by ``operator_keys``.
* :math:`F(u_k)` denotes the operator value constructed from the group outputs.
* :math:`R(u_k)` denotes the residual value constructed from the operator and updated tensors.

For residual-based methods, Phlower first constructs an operator value
:math:`F(u_k)`:

.. math::

   F(u_k) =
   \begin{cases}
     G_O(u_k), & \text{if operator\_keys is nonempty}, \\
     G_U(u_k) - u_k, & \text{otherwise}.
   \end{cases}


The group's residual function is then defined as:

.. math::

   R(u_k) =
   \begin{cases}
     -F(u_k), & \text{if is\_steady\_problem is true}, \\
     u_k - u_{\mathrm{init}} - F(u_k), & \text{otherwise}.
   \end{cases}

With ``is_steady_problem: false``, solving :math:`R(u)=0` means finding
:math:`u=u_{\mathrm{init}}+F(u)`, where the initial state remains fixed
throughout the iterations.

With ``is_steady_problem: true``, it means finding :math:`F(u)=0`.


Solver Details
--------------


Simple Iteration (simple)
^^^^^^^^^^^^^^^^^^^^^^^^^

Iteration Scheme
~~~~~~~~~~~~~~~~

Simple iteration seeks a fixed point of the update function:

.. math::

   u_{k+1} = G_U(u_k)


Configuration
~~~~~~~~~~~~~

Set ``solver_type: simple`` on the group and specify the following under
``solver_parameters``:

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Parameter
     - Default
     - Meaning
   * - ``update_keys``
     - Required
     - Nonempty list of tensors to update and check for convergence.
       Each key must appear in both the group's inputs and outputs.
   * - ``convergence_threshold``
     - ``100``
     - Positive threshold for the relative change between successive values.
       Set it explicitly to the required convergence tolerance.
   * - ``max_iterations``
     - ``100``
     - Positive integer limiting the number of group evaluations.

For example:

.. code-block:: yaml

   solver_type: simple
   solver_parameters:
     update_keys: [u]
     convergence_threshold: 0.000001
     max_iterations: 100

Only tensors in ``update_keys`` are replaced between iterations; other inputs
retain their initial values.

.. note::

   ``target_keys`` is a deprecated alias for ``update_keys``. Use
   ``update_keys`` in new configurations; do not specify both.


Convergence
~~~~~~~~~~~

For each tensor selected by ``update_keys``, the solver computes:

.. math::

   c_k = \frac{\lVert u_{k+1} - u_k \rVert_2}
              {\lVert u_k \rVert_2 + 10^{-8}}.

The norm is taken over the whole tensor. Convergence is declared only when
all updated tensors satisfy ``c_k < convergence_threshold``. The new values
are retained before the solver stops.

* At ``max_iterations``, the solver returns the last updated values even if
  convergence was not reached.

Precautions
~~~~~~~~~~~

* ``simple`` has no separate divergence threshold or early stopping rule
  for divergence.
* Near zero, the ``1e-8`` term in the denominator affects the stopping criterion.
* The default threshold is ``100`` and can accept a large relative change.
  Set a smaller threshold explicitly when tighter convergence is required.


Barzilai-Borwein (bb)
^^^^^^^^^^^^^^^^^^^^^

Iteration Scheme
~~~~~~~~~~~~~~~~

The Barzilai-Borwein method [BB1988]_ seeks a zero of the residual defined
above, using recent changes in the iterate and residual to choose a step size:

.. math::

   r_k &= R(u_k), \\
   u_{k+1} &= u_k - \alpha_k r_k, \\
   s_{k-1} &= u_k - u_{k-1}, \\
   y_{k-1} &= r_k - r_{k-1}.

The two step-size formulas are:

.. math::

   \alpha_k =
   \begin{cases}
     \dfrac{\langle s_{k-1}, y_{k-1}\rangle}
           {\langle y_{k-1}, y_{k-1}\rangle}, & \text{short}, \\
     \dfrac{\langle s_{k-1}, s_{k-1}\rangle}
           {\langle s_{k-1}, y_{k-1}\rangle}, & \text{long}.
   \end{cases}

By default, inner products sum over all its entries. With ``alpha_component_wise: true``,
they sum over all axes except the final feature axis ``f``, giving one step size per feature.

The first update uses :math:`\alpha_0=1`. Later updates also fall back to
:math:`\alpha_k=1` when the denominator is below ``1e-8`` (in absolute value
for ``long``). If any feature triggers this condition, the fallback applies
to the whole updated tensor.

Configuration
~~~~~~~~~~~~~

Set ``solver_type: bb`` on the group. ``is_steady_problem`` is a group setting;
the remaining options below belong under ``solver_parameters``.

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Parameter
     - Default
     - Meaning
   * - ``update_keys``
     - Required
     - Nonempty list of tensors to update, present in the group's inputs
       and outputs.
   * - ``operator_keys``
     - ``[]``
     - Selects operator outputs. An empty list uses
       :math:`F(u)=G_U(u)-u`. Residual keys must match ``update_keys``
       for the per-tensor BB updates.
   * - ``bb_type``
     - ``short``
     - Chooses the ``short`` or ``long`` step-size formula.
   * - ``alpha_component_wise``
     - ``false``
     - Computes a separate step size per final-axis feature when enabled.
   * - ``convergence_threshold``
     - ``0.01``
     - Positive threshold for the absolute residual norm of each tensor.
   * - ``divergence_threshold``
     - ``100``
     - Residual-norm threshold for divergence; must exceed the convergence
       threshold.
   * - ``max_iterations``
     - ``100``
     - Iteration limit. The BB runtime requires a value greater than one.
   * - ``exit_before_update_when_diverged``
     - ``false``
     - Returns the current iterate instead of the next candidate on divergence.
   * - ``skip_last_update``
     - ``false``
     - Compatibility option that returns the current iterate on any stopping
       condition. Keep ``false`` for new configurations.
   * - ``exact_backward_flag``
     - ``true``
     - Differentiates through the executed iterations. With ``false``, computes
       gradients using the adjoint method.
   * - ``adjoint_max_iterations``
     - ``100``
     - Iteration limit of BiCGStab for the adjoint system.
   * - ``adjoint_convergence_threshold``
     - ``1.0e-12``
     - Positive threshold for the absolute squared residual norm of the
       adjoint system.
   * - ``adjoint_divergence_threshold``
     - ``1.0e8``
     - Divergence threshold for the same quantity.

The ``adjoint_*`` parameters are used only with ``exact_backward_flag: false``.

For a group returning an operator value under ``u``, the following fragment
configures the steady equation :math:`F(u)=0`:

.. code-block:: yaml

   solver_type: bb
   is_steady_problem: true
   solver_parameters:
     update_keys: [u]
     operator_keys: [u]
     bb_type: short
     alpha_component_wise: false
     convergence_threshold: 0.000001
     divergence_threshold: 100
     max_iterations: 100


.. note::

  * Without ``operator_keys``, the group output is interpreted as an updated value from
    which the operator increment is calculated.
  * ``target_keys`` is deprecated. It sets both ``update_keys`` and
    ``operator_keys``; use those fields explicitly in new configurations.
  * When loading settings for versions earlier than ``0.4.0.dev1``, compatibility
    handling forces ``skip_last_update: true``. A missing top-level ``version``
    is treated as ``0.0.0`` by ``PhlowerSetting.read_yaml()``.


Convergence
~~~~~~~~~~~

Before each update, the solver measures :math:`\lVert R(u_k)\rVert_2` over the
whole tensor for every updated key. These are absolute norms, not normalized
by the initial residual or tensor size.

* Convergence requires every residual norm to be strictly below
  ``convergence_threshold``.
* Divergence is detected when every residual norm is strictly above
  ``divergence_threshold``. With multiple updated tensors, one large residual
  alone does not trigger this check. Divergence produces a warning.
* The iteration limit also stops the solver.
* By default, the returned value includes one more BB update after the
  stopping criterion is evaluated. Its residual is not rechecked. Use
  ``exit_before_update_when_diverged`` to omit that update on divergence.

Precautions
~~~~~~~~~~~

* The step-size denominator fallback depends on the numerical scale.
  Check its behavior for the data and problem formulation.
* With ``exact_backward_flag: false``, the gradient assumes that the residual
  vanishes at the returned values. The solver logs a warning when it has not
  converged. See `General Precautions`_ for the adjoint method.

Limited-Memory Broyden (broyden)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Iteration Scheme
~~~~~~~~~~~~~~~~

``Limited-Memory Broyden`` method [Broyden1965]_ seeks a zero of :math:`R(u)` using an approximation :math:`H_k` to the
inverse residual Jacobian. The update is:

.. math::

   r_k &= R(u_k), \\
   u_{k+1} &= u_k - H_k r_k.

Phlower uses a limited-memory form of the good Broyden inverse update. For
iterate and residual differences
:math:`s_{k-1}=u_k-u_{k-1}` and :math:`y_{k-1}=r_k-r_{k-1}`, each accepted pair updates
an inverse approximation as:

.. math::

   H_k = H_{k-1}
   + \frac{(s_{k-1}-H_{k-1}y_{k-1})s_{k-1}^{\mathsf{T}}H_{k-1}}
          {s_{k-1}^{\mathsf{T}}H_{k-1}y_{k-1}}.

The transpose products denote inner products over all entries of a tensor.
Phlower applies this formula through tensor operations without constructing
a dense Jacobian or inverse matrix.

For each updated key, the solver retains at most ``memory_length`` accepted
:math:`(s,y)` pairs. It rebuilds the inverse approximation from :math:`H=I`
using retained pairs in oldest-first order. The oldest pair is discarded when
an accepted new pair exceeds the limit. Thus, the first update is
:math:`u_1=u_0-R(u_0)`.

A pair is skipped if its denominator satisfies:

.. math::

   |s^{\mathsf{T}}Hy| \leq 10^{-8}\lVert s\rVert_2\lVert Hy\rVert_2.

This check is performed when inserting a pair and again when rebuilding the
approximation. Histories are independent for each updated key and start empty
on every solver invocation.

Configuration
~~~~~~~~~~~~~

Set ``solver_type: broyden`` on the group. Configure the following under
``solver_parameters``:

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Parameter
     - Default
     - Meaning
   * - ``update_keys``
     - Required
     - Nonempty list of updated tensors, present in the group's inputs
       and outputs.
   * - ``operator_keys``
     - ``[]``
     - Selects operator outputs. If empty, uses :math:`F(u)=G_U(u)-u`.
       Residual keys must match ``update_keys`` for the per-tensor updates.
   * - ``memory_length``
     - ``10``
     - Positive integer limiting the retained difference pairs per updated key.
   * - ``convergence_threshold``
     - ``0.01``
     - Positive threshold for each tensor's absolute residual norm.
   * - ``divergence_threshold``
     - ``100``
     - Residual-norm threshold for divergence; must exceed the convergence
       threshold.
   * - ``max_iterations``
     - ``100``
     - Positive integer limiting the number of iterations.
   * - ``exit_before_update_when_diverged``
     - ``false``
     - Returns the current iterate instead of the next candidate on divergence.
   * - ``exact_backward_flag``
     - ``true``
     - Differentiates through the executed iterations. With ``false``, computes
       gradients using the adjoint method.
   * - ``adjoint_max_iterations``
     - ``100``
     - Iteration limit of BiCGStab for the adjoint system.
   * - ``adjoint_convergence_threshold``
     - ``1.0e-8``
     - Positive threshold for the absolute squared residual norm of the
       adjoint system.
   * - ``adjoint_divergence_threshold``
     - ``1.0e8``
     - Divergence threshold for the same quantity.

The ``adjoint_*`` parameters are used only with ``exact_backward_flag: false``.

For a group returning an operator value under ``u``, this fragment configures
Broyden for the steady equation :math:`F(u)=0`:

.. code-block:: yaml

   solver_type: broyden
   is_steady_problem: true
   solver_parameters:
     update_keys: [u]
     operator_keys: [u]
     memory_length: 10
     convergence_threshold: 0.000001
     divergence_threshold: 100
     max_iterations: 100


Convergence
~~~~~~~~~~~

Before each update, the solver measures :math:`\lVert R(u_k)\rVert_2` over the
whole tensor for every updated key. These norms are absolute, not normalized
by the initial residual or tensor size.

* Convergence requires every residual norm to be strictly below
  ``convergence_threshold``.
* Divergence is detected when every residual norm is strictly above
  ``divergence_threshold`` and produces a warning. One large residual alone
  does not trigger this check when multiple tensors are updated.
* Reaching ``max_iterations`` also stops the solver.

Precautions
~~~~~~~~~~~

* Nonfinite initial updated values, residuals, residual norms, or adopted
  updates raise ``FloatingPointError``. This includes a nonfinite final update
  that would otherwise be returned.
* Increasing ``memory_length`` retains more history and
  increases storage and computation, without guaranteeing faster convergence.
* With ``exact_backward_flag: false``, the gradient assumes that the residual
  vanishes at the returned values. See `General Precautions`_ for the adjoint
  method.


Anderson Acceleration (anderson)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Iteration Scheme
~~~~~~~~~~~~~~~~

Anderson acceleration [Anderson1965]_ [WalkerNi2011]_ seeks a zero of
:math:`R(u)` by accelerating the fixed-point iteration
:math:`u \leftarrow u-R(u)`. Each update combines several recent iterates and
residuals instead of using only the latest one.

Let :math:`r_k=R(u_k)` and :math:`m_k=\min(k, m)`, where :math:`m` is
``memory_length``. The differences from the latest iterate are:

.. math::

   \Delta u_j = u_{k-j}-u_k, \quad
   \Delta r_j = r_{k-j}-r_k
   \quad (j=1,\dots,m_k).

With :math:`\Delta R_k=[\Delta r_1,\dots,\Delta r_{m_k}]`, the coefficients
:math:`\theta` are chosen to make :math:`r_k+\Delta R_k\theta` small, by solving
a regularized least-squares problem:

.. math::

   (\Delta R_k^{\mathsf{T}}\Delta R_k+\lambda D_k)\,\theta
   = -\Delta R_k^{\mathsf{T}}r_k,
   \quad
   D_k=\operatorname{diag}(\Delta R_k^{\mathsf{T}}\Delta R_k),

where :math:`\lambda` is ``regularization``. The next iterate is:

.. math::

   u_{k+1} = u_k-\beta r_k
   +\sum_{j=1}^{m_k}\theta_j(\Delta u_j-\beta\Delta r_j),

where :math:`\beta` is ``mixing``. The first update has no differences and is
:math:`u_1=u_0-\beta R(u_0)`.

The transpose products denote inner products over all entries of a tensor.
Because :math:`\lambda` is multiplied by :math:`D_k`, each difference is
regularized relative to its own magnitude. Differences at round-off level
compared with the largest one receive zero coefficients.

Histories and coefficients are independent for each updated key and start
empty on every solver invocation.

Configuration
~~~~~~~~~~~~~

Set ``solver_type: anderson`` on the group. Configure the following under
``solver_parameters``:

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Parameter
     - Default
     - Meaning
   * - ``update_keys``
     - Required
     - Nonempty list of updated tensors, present in the group's inputs
       and outputs.
   * - ``operator_keys``
     - ``[]``
     - Selects operator outputs. If empty, uses :math:`F(u)=G_U(u)-u`.
       Residual keys must match ``update_keys`` for the per-tensor updates.
   * - ``memory_length``
     - ``10``
     - Positive integer limiting the differences used per updated key.
   * - ``mixing``
     - ``1.0``
     - Positive mixing (damping) parameter :math:`\beta`. ``1.0`` means no
       damping.
   * - ``regularization``
     - ``0.0001``
     - Positive relative regularization :math:`\lambda` of the least-squares
       problem.
   * - ``convergence_threshold``
     - ``0.01``
     - Positive threshold for each tensor's absolute residual norm.
   * - ``divergence_threshold``
     - ``100``
     - Residual-norm threshold for divergence; must exceed the convergence
       threshold.
   * - ``max_iterations``
     - ``100``
     - Positive integer limiting the number of iterations.
   * - ``exit_before_update_when_diverged``
     - ``false``
     - Returns the current iterate instead of the next candidate on divergence.
   * - ``exact_backward_flag``
     - ``true``
     - Differentiates through the executed iterations. With ``false``, computes
       gradients using the adjoint method.
   * - ``adjoint_max_iterations``
     - ``100``
     - Iteration limit of BiCGStab for the adjoint system.
   * - ``adjoint_convergence_threshold``
     - ``1.0e-12``
     - Positive threshold for the absolute squared residual norm of the
       adjoint system.
   * - ``adjoint_divergence_threshold``
     - ``1.0e8``
     - Divergence threshold for the same quantity.

The ``adjoint_*`` parameters are used only with ``exact_backward_flag: false``.

For a group returning an operator value under ``u``, this fragment configures
Anderson acceleration for the steady equation :math:`F(u)=0`:

.. code-block:: yaml

   solver_type: anderson
   is_steady_problem: true
   solver_parameters:
     update_keys: [u]
     operator_keys: [u]
     memory_length: 10
     mixing: 1.0
     regularization: 0.0001
     convergence_threshold: 0.000001
     divergence_threshold: 100
     max_iterations: 100


Convergence
~~~~~~~~~~~

Before each update, the solver measures :math:`\lVert R(u_k)\rVert_2` over the
whole tensor for every updated key. These norms are absolute, not normalized
by the initial residual or tensor size.

* Convergence requires every residual norm to be strictly below
  ``convergence_threshold``.
* Divergence is detected when every residual norm is strictly above
  ``divergence_threshold`` and produces a warning. One large residual alone
  does not trigger this check when multiple tensors are updated.
* Reaching ``max_iterations`` also stops the solver.
* By default, the returned value includes one more update after the stopping
  criterion is evaluated. Its residual is not rechecked. Use
  ``exit_before_update_when_diverged`` to omit that update on divergence.

Precautions
~~~~~~~~~~~

* Nonfinite initial updated values, residuals, residual norms, or adopted
  updates raise ``FloatingPointError``. This includes a nonfinite final update
  that would otherwise be returned.
* If the iteration oscillates or diverges, a ``mixing`` value below ``1.0``
  shortens the step along the residual, at the possible cost of more
  iterations.
* Increasing ``memory_length`` retains more history and increases storage and
  computation, without guaranteeing faster convergence.
* With ``exact_backward_flag: false``, the gradient assumes that the residual
  vanishes at the returned values. The solver logs a warning when it has not
  converged. See `General Precautions`_ for the adjoint method.


Newton (newton)
^^^^^^^^^^^^^^^

Iteration Scheme
~~~~~~~~~~~~~~~~

Newton's method seeks a zero of :math:`R(u)` using the residual Jacobian
:math:`J(u)=\partial R/\partial u`:

.. math::

   J(u_k)\,\delta_k &= R(u_k), \\
   u_{k+1} &= u_k-\delta_k.

Phlower uses a Jacobian-free Newton-Krylov method [ChanJackson1984]_
[KnollKeyes2004]_. The linear system of each Newton step is solved by BiCGStab
without preconditioning, starting from zero. The Jacobian is never constructed; its product with a
vector :math:`v` is approximated by a forward difference of the residual:

.. math::

   J(u_k)v &\approx \frac{R(u_k+\varepsilon v)-R(u_k)}{\varepsilon}, \\
   \varepsilon &= \sqrt{\varepsilon_{\mathrm{mach}}}\,
   \frac{1+\lVert u_k\rVert_2+\lVert R(u_k)\rVert_2}{\lVert v\rVert_2},

where :math:`\varepsilon_{\mathrm{mach}}` is the machine epsilon of the data
type.

Configuration
~~~~~~~~~~~~~

Set ``solver_type: newton`` on the group. Configure the following under
``solver_parameters``:

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Parameter
     - Default
     - Meaning
   * - ``update_keys``
     - Required
     - Nonempty list of updated tensors, present in the group's inputs
       and outputs.
   * - ``operator_keys``
     - ``[]``
     - Selects operator outputs. If empty, uses :math:`F(u)=G_U(u)-u`.
       Residual keys must match ``update_keys``.
   * - ``convergence_threshold``
     - ``0.01``
     - Positive threshold for each tensor's absolute residual norm.
   * - ``divergence_threshold``
     - ``100``
     - Residual-norm threshold for divergence; must exceed the convergence
       threshold.
   * - ``max_iterations``
     - ``100``
     - Positive integer limiting the number of Newton iterations.
   * - ``exit_before_update_when_diverged``
     - ``false``
     - Returns the current iterate instead of the next candidate on divergence.
   * - ``linear_max_iterations``
     - ``100``
     - Iteration limit of BiCGStab in each Newton step; must be greater than
       one.
   * - ``linear_convergence_threshold``
     - ``1.0e-8``
     - Positive threshold for the relative squared residual of the linear
       system defined below.
   * - ``linear_divergence_threshold``
     - ``1.0e8``
     - Divergence threshold for the same quantity.
   * - ``exact_backward_flag``
     - ``true``
     - Differentiates through the executed iterations, including the
       finite differences and BiCGStab iterations of each step. With
       ``false``, computes gradients using the adjoint method.
   * - ``adjoint_max_iterations``
     - ``100``
     - Iteration limit of BiCGStab for the adjoint system.
   * - ``adjoint_convergence_threshold``
     - ``1.0e-12``
     - Positive threshold for the absolute squared residual norm of the
       adjoint system.
   * - ``adjoint_divergence_threshold``
     - ``1.0e8``
     - Divergence threshold for the same quantity.

The ``adjoint_*`` parameters are used only with ``exact_backward_flag: false``.

For a group returning an operator value under ``u``, this fragment configures
Newton's method for the steady equation :math:`F(u)=0`:

.. code-block:: yaml

   solver_type: newton
   is_steady_problem: true
   solver_parameters:
     update_keys: [u]
     operator_keys: [u]
     convergence_threshold: 0.000001
     divergence_threshold: 100
     max_iterations: 20
     linear_max_iterations: 100
     linear_convergence_threshold: 1.0e-8
     exact_backward_flag: false


Convergence
~~~~~~~~~~~

Before each update, the solver measures :math:`\lVert R(u_k)\rVert_2` over the
whole tensor for every updated key. These norms are absolute, not normalized
by the initial residual or tensor size.

* Convergence requires every residual norm to be strictly below
  ``convergence_threshold``.
* Divergence is detected when every residual norm is strictly above
  ``divergence_threshold`` and produces a warning. One large residual alone
  does not trigger this check when multiple tensors are updated.
* Reaching ``max_iterations`` also stops the solver.
* By default, the returned value includes one more Newton update after the
  stopping criterion is evaluated. Its residual is not rechecked. Use
  ``exit_before_update_when_diverged`` to omit that update on divergence.

The linear system of each Newton step has its own criterion, relative to the
current residual:

.. math::

   c = \frac{\lVert J(u_k)\delta-R(u_k)\rVert_2^2}{\lVert R(u_k)\rVert_2^2}.

For example, ``linear_convergence_threshold: 1.0e-8`` requires
:math:`\lVert J\delta-R\rVert_2` below :math:`10^{-4}\lVert R\rVert_2`.
If the linear solve does not converge, the approximate step is still used. A
warning is logged only when it diverges or breaks down.

Precautions
~~~~~~~~~~~

* Each BiCGStab iteration evaluates the group up to twice. One Newton iteration
  is therefore much more expensive than one iteration of ``bb``, ``broyden``,
  or ``anderson``; compare the number of group evaluations rather than the
  number of iterations.
* No line search or other globalization is applied. Convergence is expected
  only from an initial value sufficiently close to the solution.
* The finite difference limits the accuracy of :math:`Jv` to a relative error
  of about :math:`\sqrt{\varepsilon_{\mathrm{mach}}}`, which is
  :math:`3.5\times 10^{-4}` for ``float32``. Values of
  ``linear_convergence_threshold`` much smaller than ``1e-8`` cannot be reached
  in ``float32``.
* The residual must be differentiable near the iterates, and its Jacobian must
  be nonsingular. A singular or ill-conditioned Jacobian can break down the
  linear solve.
* Nonfinite initial updated values, residuals, residual norms, or adopted
  updates raise ``FloatingPointError``. This includes a nonfinite final update
  that would otherwise be returned.
* With ``exact_backward_flag: true``, the graph of every group evaluation is
  kept, including those in BiCGStab, which can require a large amount of
  memory.
* With ``exact_backward_flag: false``, the gradient assumes that the residual
  vanishes at the returned values. See `General Precautions`_ for the adjoint
  method.


Conjugate Gradient (cg)
^^^^^^^^^^^^^^^^^^^^^^^

Iteration Scheme
~~~~~~~~~~~~~~~~

CG method [CG1952]_ solves a linear system :math:`Ax=b`. Use it when the operator is symmetric
positive definite on the unconstrained degrees of freedom.
In Phlower, :math:`Ax_k` corresponds to the group's residual value :math:`R(x_k)`.
Therefore, the linear system solved by CG is :math:`R(x)=b`.

The following equations describe the preconditioned CG updates.
See the notation table below for meanings of the symbols used.

Starting from :math:`x_0`, initialize :math:`r_0=b-Ax_0`,
:math:`z_0=M^{-1}r_0`, :math:`p_0=z_0`, and
:math:`\rho_0=\langle r_0,z_0\rangle`.

.. math::

   a_k &= Ap_k, \\
   \alpha_k &= \frac{\rho_k}{\langle p_k,a_k\rangle}, \\
   x_{k+1} &= x_k+\alpha_k p_k, \\
   r_{k+1} &= r_k-\alpha_k a_k, \\
   z_{k+1} &= M^{-1}r_{k+1}, \\
   \rho_{k+1} &= \langle r_{k+1},z_{k+1}\rangle, \\
   p_{k+1} &= z_{k+1}+\frac{\rho_{k+1}}{\rho_k}p_k.

The equations describe the updated unknowns on the unconstrained degrees
of freedom; tensor collections and Dirichlet boundary handling are omitted.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Symbol
     - Meaning
   * - :math:`x_k`
     - Current iterate.
   * - :math:`r_k`
     - Linear-system residual :math:`b-Ax_k`.
   * - :math:`M`
     - Preconditioning matrix; :math:`M=I` without preconditioning.
   * - :math:`z_k`
     - Preconditioned residual :math:`M^{-1}r_k`.
   * - :math:`p_k`
     - Search direction.
   * - :math:`a_k=Ap_k`
     - Operator applied to the search direction. In phlower, this corresponds to the group's residual :math:`R(p_k)`.
   * - :math:`\rho_k=\langle r_k,z_k\rangle`
     - Inner product (``norm_rz``; ``norm_rz_new`` for the next iterate).
   * - :math:`\alpha_k`
     - Step size.



Configuration
~~~~~~~~~~~~~

Set ``solver_type: cg`` on the group and configure the following under
``solver_parameters``:

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Parameter
     - Default
     - Meaning
   * - ``update_keys``
     - Required
     - Nonempty list of unknown tensors, present in the group's inputs
       and outputs. Their input values provide the initial guesses.
   * - ``operator_keys``
     - ``[]``
     - Selects operator outputs for the common residual construction.
       The resulting operator keys must match ``update_keys``.
   * - ``dict_variable_to_right``
     - ``{}``
     - Maps each variable to its right-hand-side input key. An omitted unknown
       uses a zero right-hand side.
   * - ``dict_variable_to_dirichlet``
     - ``{}``
     - Maps each variable to boundary-value input keys. Without an entry, boundary
       conditions must already be handled by the operator.
   * - ``convergence_threshold``
     - ``0.01``
     - Positive threshold for the relative preconditioned residual criterion
       defined below.
   * - ``divergence_threshold``
     - ``100``
     - Upper threshold for that criterion; must exceed the convergence
       threshold.
   * - ``max_iterations``
     - ``100``
     - Iteration limit. The CG runtime requires a value greater than one.
   * - ``precondition_type``
     - ``none``
     - ``none`` or ``random_jacobi``.
   * - ``precondition_parameters``
     - ``{}``
     - For ``random_jacobi``, ``num_of_trials`` controls the number of random
       probes used to estimate the diagonal; its default is ``1``.
   * - ``exact_backward_flag``
     - ``true``
     - Differentiates through the executed iterations. With ``false``, computes
       gradients using the adjoint method.
   * - ``log_level``
     - ``warning``
     - Logging level for nonconvergence: ``warning``, ``info``, or ``debug``.



.. code-block:: yaml

    inputs: [phi, dirichlet, source]
    solver_type: cg
    is_steady_problem: true
    solver_parameters:
        max_iterations: 1000
        convergence_threshold: 1.0e-8
        divergence_threshold: 1.0e5
        update_keys: [phi]
        operator_keys: [phi]

        dict_variable_to_dirichlet:
            phi: dirichlet
        dict_variable_to_right:
            phi: source
        log_level: warning
        exact_backward_flag: true



Convergence
~~~~~~~~~~~

For each updated tensor, the stopping criterion after an update is:

.. math::

   c_{k+1} =
   \frac{|\langle r_{k+1},M^{-1}r_{k+1}\rangle|}
        {|\langle r_0,M^{-1}r_0\rangle|}.

Without preconditioning, this is the squared relative residual norm,
:math:`\lVert r_{k+1}\rVert_2^2/\lVert r_0\rVert_2^2`. For example, a threshold
of ``0.01`` corresponds to a relative residual norm below ``0.1``.

* Convergence requires every criterion to be strictly below
  ``convergence_threshold``. Divergence is detected when every criterion is
  strictly above ``divergence_threshold``.
* Before iterating, the implementation checks the initial absolute quantity
  :math:`|\langle r_0,M^{-1}r_0\rangle|` against an internal ``1e-16`` cutoff.
  Iteration is skipped unless every updated tensor meets or exceeds it.
  This cutoff is not a YAML setting.
* Divergence or reaching ``max_iterations`` returns the current iterate and
  logs nonconvergence.

Precautions
~~~~~~~~~~~

* Symmetry, positive definiteness, and linearity are not automatically
  validated. Do not use CG for a general nonlinear or nonsymmetric operator.
* With ``exact_backward_flag: false``, the backward pass solves an adjoint system
  using the same operator, relying on :math:`A^{\mathsf{T}}=A`.



BiCGStab (bicgstab)
^^^^^^^^^^^^^^^^^^^

Iteration Scheme
~~~~~~~~~~~~~~~~

BiCGStab [BiCGStab1992]_ solves a linear system :math:`Ax=b` and can handle nonsymmetric
operators. As with CG, Phlower evaluates :math:`Ax` through the group's
residual value :math:`R(x)`. This function must be a homogeneous linear map.

Let :math:`r_k=b-Ax_k` and fix the shadow residual
:math:`\widetilde r=r_0` (``r0`` in the implementation), held fixed throughout
the iterations. With right preconditioner :math:`M`, the first search
direction is :math:`p_0=r_0`. Subsequent directions use:

.. math::

   \rho_k &= \langle r_k,\widetilde r\rangle, \\
   \beta_k &= \frac{\rho_k}{\rho_{k-1}}
                \frac{\alpha_{k-1}}{\omega_{k-1}}, \\
   p_k &= r_k+\beta_k(p_{k-1}-\omega_{k-1}v_{k-1})
   \quad (k\geq 1).

For each iteration, including :math:`k=0`, compute :math:`\rho_k` and apply:

.. math::

   \widehat p_k &= M^{-1}p_k, \\
   v_k &= A\widehat p_k, \\
   \alpha_k &= \frac{\rho_k}{\langle\widetilde r,v_k\rangle}, \\
   s_k &= r_k-\alpha_k v_k, \\
   \widehat s_k &= M^{-1}s_k, \\
   t_k &= A\widehat s_k, \\
   \omega_k &= \frac{\langle t_k,s_k\rangle}{\langle t_k,t_k\rangle}, \\
   x_{k+1} &= x_k+\alpha_k\widehat p_k+\omega_k\widehat s_k, \\
   r_{k+1} &= s_k-\omega_k t_k.



Configuration
~~~~~~~~~~~~~

Set ``solver_type: bicgstab`` on the group and configure the following under
``solver_parameters``:

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Parameter
     - Default
     - Meaning
   * - ``update_keys``
     - Required
     - Nonempty list of unknown tensors, present in the group's inputs
       and outputs. Their input values provide the initial guesses.
   * - ``operator_keys``
     - ``[]``
     - Selects operator outputs for the common residual construction.
       The resulting operator keys must match ``update_keys``.
   * - ``dict_variable_to_right``
     - ``{}``
     - Maps each unknown to its right-hand-side input key. An omitted unknown
       uses a zero right-hand side.
   * - ``dict_variable_to_dirichlet``
     - ``{}``
     - Maps unknowns to boundary-value input keys. Without an entry, boundary
       conditions must already be handled by the operator.
   * - ``convergence_threshold``
     - ``0.01``
     - Positive threshold for each tensor's absolute squared residual norm.
   * - ``divergence_threshold``
     - ``100``
     - Upper threshold for that criterion; must exceed the convergence
       threshold.
   * - ``max_iterations``
     - ``100``
     - Iteration limit. The BiCGStab runtime requires a value greater than one.
   * - ``precondition_type``
     - ``none``
     - ``none`` or ``random_jacobi``.
   * - ``precondition_parameters``
     - ``{}``
     - For ``random_jacobi``, ``num_of_trials`` controls the number of random
       diagonal-estimation probes; its default is ``1``.
   * - ``exact_backward_flag``
     - ``true``
     - Uses autograd through the executed iterations. With ``false``, computes
       gradients using the adjoint method, solving a system with the transposed
       operator.
   * - ``log_level``
     - ``warning``
     - Logging level for nonconvergence: ``warning``, ``info``, or ``debug``.



.. code-block:: yaml

   inputs:
     - x      # Initial guess.
     - b      # Discrete right-hand side.
     - x_bnd  # Dirichlet values; NaN at unconstrained nodes.
   outputs: [x]  # Group modules return the discrete Laplacian Lx.
   solver_type: bicgstab
   is_steady_problem: true  # Solve -Lx = b.
   solver_parameters:
     update_keys: [x]
     operator_keys: [x]
     dict_variable_to_right:
       x: b
     dict_variable_to_dirichlet:
       x: x_bnd
     convergence_threshold: 1.0e-8
     divergence_threshold: 1.0e5
     max_iterations: 200
     precondition_type: none
     exact_backward_flag: true
     log_level: warning


Convergence
~~~~~~~~~~~

After each full update, the stopping criterion for each updated tensor is:

.. math::

   c_{k+1}=\lVert r_{k+1}\rVert_2^2.

Unlike CG, this criterion is not divided by its initial value. For example,
``convergence_threshold: 0.01`` requires an absolute residual norm below
``0.1``, rather than a relative reduction by that factor.


* Convergence requires every criterion to be strictly below
  ``convergence_threshold``. Divergence is detected when every criterion is
  strictly above ``divergence_threshold``.
* The initial squared residual norms are checked against an internal
  ``1e-16`` cutoff. Iteration is skipped unless every updated tensor meets
  or exceeds it. This cutoff is not a YAML setting.
* At the iteration limit, the solver returns the current iterate and logs
  nonconvergence.

Precautions
~~~~~~~~~~~

* Linearity is not automatically validated. Nonsymmetric systems are allowed.
* With ``exact_backward_flag: false``, gradients are computed using the
  adjoint method, which requires solving an adjoint system. This assumes
  that the solution is sufficiently converged.


General Precautions
-------------------

* Convergence depends on the problem, initial values, and solver, and is not
  guaranteed. Iteration can oscillate or diverge; simple iteration can diverge
  even when a fixed point exists.
* Reaching ``max_iterations`` does not imply convergence. Check the stopping
  criterion and returned solution for the problem of interest.
* Choose thresholds according to each solver's stopping criterion and the
  numerical scale. Absolute residual norms also depend on tensor size;
  thresholds are not interchangeable across solvers.
* With ``exact_backward_flag: false``, gradients are computed using the
  adjoint method, which requires solving an adjoint system. This assumes
  that the solution is sufficiently converged.
* Updated tensors must retain compatible shapes and physical dimensions
  across iterations.
* Additional iterations increase computation. Gradient calculation and memory
  usage depend on the solver's backward implementation.

See :doc:`../../reference/settings` for detailed configuration fields.


References
----------

.. [BB1988] Jonathan Barzilai and Jonathan M. Borwein.
   Two-point step size gradient methods.
   *IMA Journal of Numerical Analysis*, 8(1):141-148, 1988.

.. [Broyden1965] C. G. Broyden.
    A Class of Methods for Solving Nonlinear Simultaneous Equations
    *Journal: Math. Comp.* 19 (1965), 577-593

.. [Anderson1965] Donald G. Anderson.
    Iterative Procedures for Nonlinear Integral Equations
    *Journal of the ACM*, 12(4):547-560, 1965.

.. [WalkerNi2011] Homer F. Walker and Peng Ni.
    Anderson Acceleration for Fixed-Point Iterations
    *SIAM Journal on Numerical Analysis*, 49(4):1715-1735, 2011.

.. [ChanJackson1984] Tony F. Chan and Kenneth R. Jackson.
    Nonlinearly Preconditioned Krylov Subspace Methods for Discrete Newton Algorithms
    *SIAM Journal on Scientific and Statistical Computing*, 5(3):533-542, 1984.

.. [KnollKeyes2004] D. A. Knoll and D. E. Keyes.
    Jacobian-free Newton-Krylov methods: a survey of approaches and applications
    *Journal of Computational Physics*, 193(2):357-397, 2004.

.. [CG1952] Hestenes, Magnus R.; Stiefel, Eduard
    Methods of Conjugate Gradients for Solving Linear Systems
    *Journal of Research of the National Bureau of Standards* 49 (6).

.. [BiCGStab1992] Van der Vorst, H. A
    Bi-CGSTAB: A Fast and Smoothly Converging Variant of Bi-CG for the Solution of Nonsymmetric Linear Systems
    *SIAM Journal on Scientific and Statistical Computing*, 13(2):631-644, 1992.

