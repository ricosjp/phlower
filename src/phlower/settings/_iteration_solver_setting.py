from __future__ import annotations

import abc
from typing import Annotated, Any, Literal, Self

import pydantic
from packaging.version import Version
from pydantic import (
    PlainSerializer,
    PlainValidator,
    SerializationInfo,
    ValidationInfo,
)
from typing_extensions import deprecated

from phlower.utils import get_logger
from phlower.utils.enums import (
    PhlowerCGPreconditionType,
    PhlowerIterationSolverType,
)

_logger = get_logger(__name__)


class ICGPreconditionSetting(metaclass=abc.ABCMeta):
    @abc.abstractmethod
    def get_precondition_type(self) -> str: ...


class NoneCGPreconditionSetting(pydantic.BaseModel, ICGPreconditionSetting):
    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    def get_precondition_type(self) -> str:
        return PhlowerCGPreconditionType.none.value


class RandomJacobiCGPreconditionSetting(
    pydantic.BaseModel, ICGPreconditionSetting
):
    num_of_trials: int = pydantic.Field(default_factory=1)

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    def get_precondition_type(self) -> str:
        return PhlowerCGPreconditionType.random_jacobi.value


_cg_precondition_name_to_setting: dict[str, ICGPreconditionSetting] = {
    PhlowerCGPreconditionType.none.value: NoneCGPreconditionSetting,
    PhlowerCGPreconditionType.random_jacobi.value: RandomJacobiCGPreconditionSetting,  # noqa: E501
}


def _cg_precondition_validate(
    vals: dict, info: ValidationInfo
) -> ICGPreconditionSetting:
    cg_precondition_type = info.data["precondition_type"]

    if cg_precondition_type not in PhlowerCGPreconditionType.__members__:
        raise NotImplementedError(
            f"precondition_type: {cg_precondition_type} is not implemented."
        )
    setting_cls: pydantic.BaseModel = _cg_precondition_name_to_setting[
        cg_precondition_type
    ]
    return setting_cls.model_validate(vals, context=info.context)


def _cg_precondition_serialize(
    v: pydantic.BaseModel, info: SerializationInfo
) -> dict[str, Any]:
    return v.model_dump()


class IPhlowerIterationSolverSetting(metaclass=abc.ABCMeta):
    @abc.abstractmethod
    def get_update_keys(self) -> list[str]: ...


class EmptySolverSetting(pydantic.BaseModel, IPhlowerIterationSolverSetting):
    def get_update_keys(self) -> list[str]:
        return []

    # special keyward to forbid extra fields in pydantic
    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)


class SimpleSolverSetting(pydantic.BaseModel, IPhlowerIterationSolverSetting):
    target_keys: list[str] = pydantic.Field(
        default_factory=list,
        deprecated=deprecated(
            "target_keys is deprecated. "
            "Use update_keys and residual_keys instead."
        ),
        exclude=True,
    )
    """
    Deprecated: List of variable names to be optimized.
    Use update_keys and residual_keys instead.
    """

    convergence_threshold: float = pydantic.Field(100, gt=0)
    """
    Convergence threshold for the solver.
    """

    max_iterations: int = pydantic.Field(100, gt=0)
    """
    Maximum number of iterations for the solver.
    """

    update_keys: list[str] = pydantic.Field(default_factory=list)
    """
    List of variable names to be updated by the solver.
    If empty list is given, update_keys are set to be same as target_keys.
    """

    # special keyward to forbid extra fields in pydantic
    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    @pydantic.model_validator(mode="before")
    def pass_target_keys_to_update_and_residual_keys(
        cls, vals: dict[str, Any]
    ) -> dict[str, Any]:
        if not vals.get("target_keys"):
            # None or empty target_keys
            return vals

        target_keys = vals["target_keys"]
        if vals.get("update_keys"):
            raise ValueError(
                "Cannot set both target_keys and update_keys. "
                "target_keys is deprecated. "
                "Use update_keys instead."
            )

        vals["update_keys"] = target_keys
        vals.pop("target_keys")

        return vals

    @pydantic.model_validator(mode="after")
    def empty_list_is_not_allowed(self) -> Self:
        assert len(self.update_keys) > 0, (
            "Set at least one target item for target_keys in solver settings"
        )

        return self

    def get_update_keys(self) -> list[str]:
        return self.update_keys


class BarzilaiBoweinSolverSetting(
    pydantic.BaseModel, IPhlowerIterationSolverSetting
):
    target_keys: list[str] = pydantic.Field(
        default_factory=list,
        deprecated=deprecated(
            "target_keys is deprecated. "
            "Use update_keys and residual_keys instead."
        ),
        exclude=True,
    )
    """
    Deprecated: List of variable names to be optimized.
    Use update_keys and residual_keys instead.
    """

    convergence_threshold: float = pydantic.Field(0.01, gt=0)
    """
    Convergence threshold for the solver.
    """

    max_iterations: int = pydantic.Field(100, gt=0)
    """
    Maximum number of iterations for the solver.
    """

    divergence_threshold: float = pydantic.Field(100, gt=0)
    """
    Divergence threshold for the solver.
    """

    alpha_component_wise: bool = False

    bb_type: Literal["short", "long"] = "short"
    """
    Type of Barzilai-Borwein method.
    Choose from "short" or "long". Defaults to "short".
    """

    update_keys: list[str] = pydantic.Field(default_factory=list)
    """
    List of variable names to be updated by the solver.
    If empty list is given, update_keys are set to be same as target_keys.
    """

    operator_keys: list[str] = pydantic.Field(default_factory=list)
    """
    List of residual variable names to calculate residuals for.
    If empty list is given, residual values are calculated for
    substracting values of target_keys.
    """

    exit_before_update_when_diverged: bool = False
    """
    Whether to exit the iteration before updating variables when diverged.
    If False, the solver will update variables even when diverged,
    and then exit the iteration. Defaults to False.
    """

    skip_last_update: bool = False
    """
    Whether to skip the last update when the iteration is converged.
    This is just for backward compatibility with the old implementation,
    and it is recommended to set this to False. Defaults to False.
    """

    exact_backward_flag: bool = pydantic.Field(default=True)
    """
    If True, the backward operation is strictly reversing of all the
    BB iterations. If False, the gradient at the converged values is
    computed by the adjoint method, which does not keep the iteration graph.
    """

    adjoint_max_iterations: int = pydantic.Field(100, gt=0)
    """
    Maximum number of iteration for BiCGStab in adjoint method
    """

    adjoint_convergence_threshold: float = pydantic.Field(1.0e-12, gt=0)
    """
    Convergence threshold for BiCGStab in adjoint method.
    Applied to the squared residual norm of the adjoint system as an
    absolute value.
    """

    adjoint_divergence_threshold: float = pydantic.Field(1.0e8, gt=0)
    """
    Divergence threshold for BiCGStab in adjoint method.
    Applied to the squared residual norm of the adjoint system as an
    absolute value.
    """

    # special keyward to forbid extra fields in pydantic
    model_config = pydantic.ConfigDict(
        extra="forbid", frozen=True, validate_default=True
    )

    @pydantic.field_validator("skip_last_update")
    @classmethod
    def check_skip_last_update(
        cls, v: bool | None, info: ValidationInfo
    ) -> bool:
        context = info.context or {}
        version = context.get("version")
        if version is None:
            return v

        if Version(version) < Version("0.4.0.dev1"):
            _logger.info(
                "For backward compatibility, the value of skip_last_update "
                "is set to True for version lower than 0.4.0.dev1. "
            )
            return True

        return v

    @pydantic.model_validator(mode="before")
    def pass_target_keys_to_update_and_residual_keys(
        cls, vals: dict[str, Any]
    ) -> dict[str, Any]:
        if not vals.get("target_keys"):
            # None or empty target_keys
            return vals

        target_keys = vals["target_keys"]
        if vals.get("update_keys"):
            raise ValueError(
                "Cannot set both target_keys and update_keys. "
                "target_keys is deprecated. "
                "Use update_keys instead."
            )
        if vals.get("operator_keys"):
            raise ValueError(
                "Cannot set both target_keys and operator_keys. "
                "target_keys is deprecated. "
                "Use operator_keys instead."
            )

        vals["update_keys"] = target_keys
        vals["operator_keys"] = target_keys
        vals.pop("target_keys")

        return vals

    @pydantic.model_validator(mode="after")
    def empty_list_is_not_allowed(self) -> list[str]:
        assert len(self.update_keys) > 0, (
            "Set at least one target item for target_keys in solver settings"
        )

        return self

    @pydantic.model_validator(mode="after")
    def convergence_must_be_less_than_divergence(self) -> Self:
        assert self.convergence_threshold < self.divergence_threshold, (
            "convergence threshold must be less than divergence_threshold"
        )
        return self

    def get_update_keys(self) -> list[str]:
        return self.update_keys


class BroydenSolverSetting(pydantic.BaseModel, IPhlowerIterationSolverSetting):
    convergence_threshold: float = pydantic.Field(0.01, gt=0)
    """
    Convergence threshold for the solver.
    """

    max_iterations: int = pydantic.Field(100, gt=0)
    """
    Maximum number of iterations for the solver.
    """

    divergence_threshold: float = pydantic.Field(100, gt=0)
    """
    Divergence threshold for the solver.
    """

    memory_length: int = pydantic.Field(10, gt=0)
    """
    Maximum number of recent (s, y) pairs retained for limited-memory Broyden.
    """

    update_keys: list[str] = pydantic.Field(default_factory=list)
    """
    List of variable names to be updated by the solver.
    """

    operator_keys: list[str] = pydantic.Field(default_factory=list)
    """
    List of residual variable names to calculate residuals for.
    If empty list is given, residual values are calculated for
    subtracting values of update_keys.
    """

    exit_before_update_when_diverged: bool = False
    """
    Whether to exit the iteration before updating variables when diverged.
    If False, the solver will update variables even when diverged,
    and then exit the iteration. Defaults to False.
    """

    exact_backward_flag: bool = pydantic.Field(default=True)
    """
    If True, the backward operation is strictly reversing of all the
    Broyden iterations. If False, the gradient at the converged values is
    computed by the adjoint method, which does not keep the iteration graph.
    """

    adjoint_max_iterations: int = 100
    """
    Maximum number of iteration for BiCGStab in adjoint method
    """

    adjoint_convergence_threshold: float = 1.0e-8
    """
    Convergence threshold for BiCGStab in adjoint method.
    Applied to the squared residual norm of the adjoint system as an
    absolute value.
    """

    adjoint_divergence_threshold: float = 1.0e8
    """
    Divergence threshold for BiCGStab in adjoint method.
    Applied to the squared residual norm of the adjoint system as an
    absolute value.
    """

    # special keyword to forbid extra fields in pydantic
    model_config = pydantic.ConfigDict(
        extra="forbid", frozen=True, validate_default=True
    )

    @pydantic.model_validator(mode="after")
    def empty_list_is_not_allowed(self) -> list[str]:
        assert len(self.update_keys) > 0, (
            "Set at least one update item for update_keys in solver settings"
        )

        return self

    @pydantic.model_validator(mode="after")
    def convergence_must_be_less_than_divergence(self) -> Self:
        assert self.convergence_threshold < self.divergence_threshold, (
            "convergence threshold must be less than divergence_threshold"
        )
        return self

    def get_update_keys(self) -> list[str]:
        return self.update_keys


class AndersonAccelerationSolverSetting(
    pydantic.BaseModel, IPhlowerIterationSolverSetting
):
    convergence_threshold: float = pydantic.Field(0.01, gt=0)
    """
    Convergence threshold for the solver.
    """

    max_iterations: int = pydantic.Field(100, gt=0)
    """
    Maximum number of iterations for the solver.
    """

    divergence_threshold: float = pydantic.Field(100, gt=0)
    """
    Divergence threshold for the solver.
    """

    memory_length: int = pydantic.Field(10, gt=0)
    """
    Maximum number of recent difference pairs (Delta x, Delta g)
    used to compute the mixing coefficients.
    """

    mixing: float = pydantic.Field(1.0, gt=0)
    """
    Mixing (damping) parameter beta applied to the fixed-point residual.
    Defaults to 1.0 (undamped).
    """

    regularization: float = pydantic.Field(1e-4, gt=0)
    """
    Relative ridge parameter for the least-squares problem of the mixing
    coefficients. Each column of the residual-difference matrix is
    regularized relative to its own squared norm, which bounds the
    condition number by (memory_length + regularization) / regularization
    and keeps the solve differentiable when the history is nearly
    linearly dependent.
    """

    update_keys: list[str] = pydantic.Field(default_factory=list)
    """
    List of variable names to be updated by the solver.
    """

    operator_keys: list[str] = pydantic.Field(default_factory=list)
    """
    List of residual variable names to calculate residuals for.
    If empty list is given, residual values are calculated for
    subtracting values of update_keys.
    """

    exit_before_update_when_diverged: bool = False
    """
    Whether to exit the iteration before updating variables when diverged.
    If False, the solver will update variables even when diverged,
    and then exit the iteration. Defaults to False.
    """

    exact_backward_flag: bool = pydantic.Field(default=True)
    """
    If True, the backward operation is strictly reversing of all the
    Anderson Acceleration iterations. If False, the gradient at the converged
    values is computed by the adjoint method, which does not keep the
    iteration graph.
    """

    adjoint_max_iterations: int = pydantic.Field(100, gt=0)
    """
    Maximum number of iteration for BiCGStab in adjoint method
    """

    adjoint_convergence_threshold: float = pydantic.Field(1.0e-12, gt=0)
    """
    Convergence threshold for BiCGStab in adjoint method.
    Applied to the squared residual norm of the adjoint system as an
    absolute value.
    """

    adjoint_divergence_threshold: float = pydantic.Field(1.0e8, gt=0)
    """
    Divergence threshold for BiCGStab in adjoint method.
    Applied to the squared residual norm of the adjoint system as an
    absolute value.
    """

    # special keyword to forbid extra fields in pydantic
    model_config = pydantic.ConfigDict(
        extra="forbid", frozen=True, validate_default=True
    )

    @pydantic.model_validator(mode="after")
    def empty_list_is_not_allowed(self) -> Self:
        assert len(self.update_keys) > 0, (
            "Set at least one update item for update_keys in solver settings"
        )

        return self

    @pydantic.model_validator(mode="after")
    def convergence_must_be_less_than_divergence(self) -> Self:
        assert self.convergence_threshold < self.divergence_threshold, (
            "convergence threshold must be less than divergence_threshold"
        )
        return self

    def get_update_keys(self) -> list[str]:
        return self.update_keys


class NewtonSolverSetting(pydantic.BaseModel, IPhlowerIterationSolverSetting):
    convergence_threshold: float = pydantic.Field(0.01, gt=0)
    """
    Convergence threshold for the solver.
    """

    max_iterations: int = pydantic.Field(100, gt=0)
    """
    Maximum number of iterations for the solver.
    """

    divergence_threshold: float = pydantic.Field(100, gt=0)
    """
    Divergence threshold for the solver.
    """

    update_keys: list[str] = pydantic.Field(default_factory=list)
    """
    List of variable names to be updated by the solver.
    """

    operator_keys: list[str] = pydantic.Field(default_factory=list)
    """
    List of residual variable names to calculate residuals for.
    If empty list is given, residual values are calculated for
    subtracting values of update_keys.
    """

    exit_before_update_when_diverged: bool = False
    """
    Whether to exit the iteration before updating variables when diverged.
    If False, the solver will update variables even when diverged,
    and then exit the iteration. Defaults to False.
    """

    linear_max_iterations: int = pydantic.Field(100, gt=1)
    """
    Maximum number of iterations for BiCGStab solving the Newton step
    J dx = R.
    """

    linear_convergence_threshold: float = pydantic.Field(1.0e-8, gt=0)
    """
    Convergence threshold for BiCGStab solving the Newton step J dx = R.
    Applied to the squared residual norm relative to ||R||^2,
    e.g. 1e-8 means ||J dx - R|| < 1e-4 ||R||.
    Since J v is approximated by finite differences, values much smaller
    than about 1e-8 cannot be reached in float32.
    """

    linear_divergence_threshold: float = pydantic.Field(1.0e8, gt=0)
    """
    Divergence threshold for BiCGStab solving the Newton step J dx = R.
    Applied to the squared residual norm relative to ||R||^2.
    """

    exact_backward_flag: bool = pydantic.Field(default=True)
    """
    If True, the backward operation is strictly reversing of all the
    Newton iterations, including the finite differences and BiCGStab
    iterations of each step, which is costly. If False, the gradient at the
    converged values is computed by the adjoint method, which does not keep
    the iteration graph.
    """

    adjoint_max_iterations: int = pydantic.Field(100, gt=0)
    """
    Maximum number of iteration for BiCGStab in adjoint method
    """

    adjoint_convergence_threshold: float = pydantic.Field(1.0e-12, gt=0)
    """
    Convergence threshold for BiCGStab in adjoint method.
    Applied to the squared residual norm of the adjoint system as an
    absolute value.
    """

    adjoint_divergence_threshold: float = pydantic.Field(1.0e8, gt=0)
    """
    Divergence threshold for BiCGStab in adjoint method.
    Applied to the squared residual norm of the adjoint system as an
    absolute value.
    """

    # special keyword to forbid extra fields in pydantic
    model_config = pydantic.ConfigDict(
        extra="forbid", frozen=True, validate_default=True
    )

    @pydantic.model_validator(mode="after")
    def empty_list_is_not_allowed(self) -> Self:
        assert len(self.update_keys) > 0, (
            "Set at least one update item for update_keys in solver settings"
        )

        return self

    @pydantic.model_validator(mode="after")
    def convergence_must_be_less_than_divergence(self) -> Self:
        assert self.convergence_threshold < self.divergence_threshold, (
            "convergence threshold must be less than divergence_threshold"
        )
        return self

    def get_update_keys(self) -> list[str]:
        return self.update_keys


CGPreconditionParameters = Annotated[
    ICGPreconditionSetting,
    PlainValidator(_cg_precondition_validate),
    PlainSerializer(_cg_precondition_serialize),
]


class ConjugateGradientSolverSetting(
    pydantic.BaseModel, IPhlowerIterationSolverSetting
):
    convergence_threshold: float = pydantic.Field(0.01, gt=0)
    """
    Convergence threshold for the solver.
    """

    max_iterations: int = pydantic.Field(100, gt=0)
    """
    Maximum number of iterations for the solver.
    """

    divergence_threshold: float = pydantic.Field(100, gt=0)
    """
    Divergence threshold for the solver.
    """

    update_keys: list[str] = pydantic.Field(default_factory=list)
    """
    List of variable names to be updated by the solver.
    """

    operator_keys: list[str] = pydantic.Field(default_factory=list)
    """
    List of residual variable names to calculate residuals for.
    If empty list is given, residual values are calculated for
    substracting values of update_keys.
    """

    dict_variable_to_right: dict[str, str] = pydantic.Field(
        default_factory=dict
    )
    """
    Dict to map from variable names to names of the corresponding right hand
    side variables. If a item is not found, assume the right hand side is zero
    for that key.
    """

    dict_variable_to_dirichlet: dict[str, str] = pydantic.Field(
        default_factory=dict
    )
    """
    Dict to map from variable names to names of the corresponding dirichlet
    boundary variables. If a item is not found, assume the dirichlet is
    already considered in the operator.
    """

    exact_backward_flag: bool = pydantic.Field(default=True)
    """
    If True, the backward operation is strictly reversing of the CG method.
    If False, the backward operation is memory-saving approximated approach.
    """

    log_level: str = pydantic.Field("warning", frozen=True)
    """
    Log level for unconvergent case.
    """

    precondition_type: str = pydantic.Field("none", frozen=True)
    """
    Preconditioner type for the solver.
    """

    precondition_parameters: CGPreconditionParameters = pydantic.Field(
        default_factory=dict, validate_default=True, frozen=True
    )
    """
    Parameters to pass preconditioner. Contents depends on preconditioner_type
    """

    # special keyward to forbid extra fields in pydantic
    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    @pydantic.model_validator(mode="after")
    def empty_list_is_not_allowed(self) -> list[str]:
        assert len(self.update_keys) > 0, (
            "Set at least one update item for update_keys in solver settings"
        )

        return self

    @pydantic.model_validator(mode="after")
    def convergence_must_be_less_than_divergence(self) -> Self:
        assert self.convergence_threshold < self.divergence_threshold, (
            "convergence threshold must be less than divergence_threshold"
        )
        return self

    def get_update_keys(self) -> list[str]:
        return self.update_keys


class BiCGStabSolverSetting(pydantic.BaseModel, IPhlowerIterationSolverSetting):
    convergence_threshold: float = pydantic.Field(0.01, gt=0)
    """
    Convergence threshold for the solver.
    """

    max_iterations: int = pydantic.Field(100, gt=0)
    """
    Maximum number of iterations for the solver.
    """

    divergence_threshold: float = pydantic.Field(100, gt=0)
    """
    Divergence threshold for the solver.
    """

    update_keys: list[str] = pydantic.Field(default_factory=list)
    """
    List of variable names to be updated by the solver.
    """

    operator_keys: list[str] = pydantic.Field(default_factory=list)
    """
    List of residual variable names to calculate residuals for.
    If empty list is given, residual values are calculated for
    substracting values of update_keys.
    """

    dict_variable_to_right: dict[str, str] = pydantic.Field(
        default_factory=dict
    )
    """
    Dict to map from variable names to names of the corresponding right hand
    side variables. If a item is not found, assume the right hand side is zero
    for that key.
    """

    dict_variable_to_dirichlet: dict[str, str] = pydantic.Field(
        default_factory=dict
    )
    """
    Dict to map from variable names to names of the corresponding dirichlet
    boundary variables. If a item is not found, assume the dirichlet is
    already considered in the operator.
    """

    exact_backward_flag: bool = pydantic.Field(default=True)
    """
    If True, the backward operation is strictly reversing of the CG method.
    If False, the backward operation is memory-saving approximated approach.
    """

    log_level: str = pydantic.Field("warning", frozen=True)
    """
    Log level for unconvergent case.
    """

    precondition_type: str = pydantic.Field("none", frozen=True)
    """
    Preconditioner type for the solver.
    """

    precondition_parameters: CGPreconditionParameters = pydantic.Field(
        default_factory=dict, validate_default=True, frozen=True
    )
    """
    Parameters to pass preconditioner. Contents depends on preconditioner_type
    """

    # special keyward to forbid extra fields in pydantic
    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    @pydantic.model_validator(mode="after")
    def empty_list_is_not_allowed(self) -> list[str]:
        assert len(self.update_keys) > 0, (
            "Set at least one update item for update_keys in solver settings"
        )

        return self

    @pydantic.model_validator(mode="after")
    def convergence_must_be_less_than_divergence(self) -> Self:
        assert self.convergence_threshold < self.divergence_threshold, (
            "convergence threshold must be less than divergence_threshold"
        )
        return self

    def get_update_keys(self) -> list[str]:
        return self.update_keys


_name_to_setting: dict[str, IPhlowerIterationSolverSetting] = {
    PhlowerIterationSolverType.none.value: EmptySolverSetting,
    PhlowerIterationSolverType.simple.value: SimpleSolverSetting,
    PhlowerIterationSolverType.bb.value: BarzilaiBoweinSolverSetting,
    PhlowerIterationSolverType.cg.value: ConjugateGradientSolverSetting,
    PhlowerIterationSolverType.bicgstab.value: BiCGStabSolverSetting,
    PhlowerIterationSolverType.broyden.value: BroydenSolverSetting,
    PhlowerIterationSolverType.anderson.value: (
        AndersonAccelerationSolverSetting
    ),
    PhlowerIterationSolverType.newton.value: NewtonSolverSetting,
}


def _validate(
    vals: dict, info: ValidationInfo
) -> IPhlowerIterationSolverSetting:
    solver_type = info.data["solver_type"]

    if solver_type not in PhlowerIterationSolverType.__members__:
        raise NotImplementedError(
            f"solver_type: {solver_type} is not implemented."
        )

    setting_cls: pydantic.BaseModel = _name_to_setting[solver_type]
    # NOTE: Need to pass other fields of info ?
    return setting_cls.model_validate(vals, context=info.context)


def _serialize(
    v: pydantic.BaseModel, info: SerializationInfo
) -> dict[str, Any]:
    return v.model_dump()


SolverParameters = Annotated[
    IPhlowerIterationSolverSetting,
    PlainValidator(_validate),
    PlainSerializer(_serialize),
]
