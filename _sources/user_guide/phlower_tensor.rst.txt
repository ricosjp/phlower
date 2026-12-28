PhlowerTensor
=============


`PhlowerTensor` is the core data structure in Phlower, having following key characteristics:

- PyTorch compatible: Built on top of PyTorch, leveraging its tensor operations and GPU acceleration.
- Physical dimensions: Having associated physical dimensions, such as length, time, or mass.
- Shape semantics: The shape of the tensor carries semantic meaning related to its physical variables.


PyTorch Compatibility
---------------------

`PhlowerTensor` is designed to be thin wrapper around PyTorch tensors, 
adding physical dimension metadata and shape semantics.
It allows for seamless integration with existing PyTorch code
while providing additional physical dimension awareness.


Most standard tensor operations are supported on `PhlowerTensor`.


.. code-block:: python

    import torch
    from phlower import phlower_tensor

    # Creating a PhlowerTensor from a PyTorch tensor
    raw_tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    velocity = phlower_tensor(raw_tensor, dimension={"L": 1, "T": -1})

    # Converting back to a PyTorch tensor
    print(type(velocity.to_tensor()))

    # Standard tensor operations
    torch.add(velocity, velocity)
    torch.mul(velocity, velocity)
    torch.sub(velocity, velocity)
    torch.div(velocity, velocity)



Physical Dimensions
--------------------

`PhlowerTensor` carries physical dimension metadata, which allows it to represent quantities with meaningful physical dimensions.
We can ensure that operations are performed with consistent physical dimensions.

For example, a velocity tensor has dimensions of length over time.
Velocity is allowed to add with another velocity tensor,
but not with a tensor of different physical dimensions such as pressure.

.. code-block:: python

    import torch
    from phlower import phlower_tensor

    velocity1 = phlower_tensor(torch.rand(10), dimension={"L": 1, "T": -1})
    velocity2 = phlower_tensor(torch.rand(10), dimension={"L": 1, "T": -1})

    # Adding two velocity tensors is allowed since they have the same physical dimensions
    velocity_sum = velocity1 + velocity2

    pressure = phlower_tensor(torch.rand(10), dimension={"M": 1, "L": -1, "T": -2})
    try:
        velocity1 + pressure
    except ValueError as e:
        print(e)
        # Out: Add operation for different physical dimensions is not allowed.




Shape Semantics
----------------

`PhlowerTensor` carries shape semantics,
meaning that each axis of the tensor has a specific semantic
meaning related to the physical variables it represents.

Two types of shape semantics are commonly used:

1. **Node-based Semantics**: Physical quantities are associated with specific nodes in a computational graph or mesh.
2. **Grid-based Semantics**: Physical quantities are associated with specific points on a grid.


Node-based Semantics
^^^^^^^^^^^^^^^^^^^^

In node-based semantics, each axis of the tensor is assumed to correspond to following meaning.

.. figure:: ../_static/images/node_base_shapepattern.png
   :alt: Node-based shape pattern of a PhlowerTensor
   :width: 600px
   :align: center


As a example, Let's consider time-series physical quantity at point cloud nodes.
If the tensor represents velocity at point cloud nodes,
its shape is `(num_time, num_nodes, num_dimensions, 1)`,
where `num_time` is the number of time steps, and
`num_nodes` is the number of points in the cloud,
`num_dimensions` is the spatial dimensionality (e.g., 3 for 3D),
and the last dimension is a singleton for potential broadcasting.

String representation of the shape pattern can be obtained using `get_pattern()` method
of the `shape_pattern` attribute of the `PhlowerTensor` instance.

* `t` represents the time axis.
* `n` represents the node axis.
* `d{0,1,...}` represents the remaining rank axes.
* `f` represents the feature axis.


.. code-block:: python

    import torch
    from phlower import phlower_tensor

    velocity = phlower_tensor(
        torch.rand(5, 10, 3, 1), dimension={"L": 1, "T": -1}, is_time_series=True
    )

    print(velocity.n_vertices())
    # Out: 10

    print(velocity.rank())
    # Out: 1

    print(velocity.time_series_length)
    # Out: 5

    print(velocity.shape_pattern.get_pattern())
    # Out: t n d0 f



Grid-based Semantics
^^^^^^^^^^^^^^^^^^^^

In grid-based semantics, each axis of the tensor is assumed to correspond to following meaning.


.. figure:: ../_static/images/grid_base_shapepattern.png
   :alt: Grid-based shape pattern of a PhlowerTensor
   :width: 600px
   :align: center


As a example, let's consider a physical quantity defined on a 3D grid over time.
If the tensor represents velocity on the grid, its shape is `(num_time, num_x, num_y, num_z, num_dimensions, 1)`,
where `num_time` is the number of time steps,
`num_x`, `num_y`, and `num_z` are the number of grid points along each spatial dimension,
`num_dimensions` is the spatial dimensionality (e.g., 3 for 3D),
and the last dimension is a singleton for potential broadcasting.


.. code-block:: python

    import torch
    from phlower import phlower_tensor

    velocity = phlower_tensor(
        torch.rand(5, 10, 20, 30, 3, 1),
        dimension={"L": 1, "T": -1},
        is_voxel=True,
        is_time_series=True,
    )

    # Print the number of vertices (grid points) in the velocity tensor
    print(velocity.n_vertices())
    # Out: 10 * 20 * 30 = 6000

    print(velocity.time_series_length)
    # Out: 5

    print(velocity.shape_pattern.get_pattern())
    # Out: t x y z d0 f
