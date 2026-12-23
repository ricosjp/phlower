from enum import Enum, StrEnum


class PhlowerFileExtType(Enum):
    NPY = ".npy"
    NPYENC = ".npy.enc"
    NPZ = ".npz"
    NPZENC = ".npz.enc"
    # PKL = ".pkl"
    # PKLENC = ".pkl.enc"
    PTH = ".pth"
    PTHENC = ".pth.enc"
    YAML = ".yaml"
    YML = ".yml"
    YAMLENC = ".yaml.enc"
    YMLENC = ".yml.enc"
    CSV = ".csv"


class ModelSelectionType(Enum):
    BEST = "best"
    LATEST = "latest"
    TRAIN_BEST = "train_best"
    SPECIFIED = "specified"


class TrainerSavedKeyType(StrEnum):
    epoch = "epoch"
    validation_loss = "validation_loss"
    model_state_dict = "model_state_dict"
    scheduled_optimizer = "scheduled_optimizer"
    elapsed_time = "elapsed_time"
    handler_runners = "handler_runners"


class LossType(Enum):
    MSE = "mse"


class DirectoryType(Enum):
    RAW = 0
    INTERIM = 1
    PREPROCESSED = 2


class PhlowerScalerName(StrEnum):
    identity = "identity"
    isoam_scale = "isoam_scale"
    max_abs_powered = "max_abs_powered"
    min_max = "min_max"
    # SPARSE_STD = "sparse_std"
    standardize = "standardize"
    std_scale = "std_scale"
    logit_transform = "logit_transform"
    physical_nondimensionalize = "physical_nondimensionalize"


class ActivationType(StrEnum):
    gelu = "gelu"
    identity = "identity"
    inversed_leaky_relu0p5 = "inversed_leaky_relu0p5"
    inversed_smooth_leaky_relu = "inversed_smooth_leaky_relu"
    leaky_relu0p5 = "leaky_relu0p5"
    leaky_relum0p5 = "leaky_relum0p5"
    relu = "relu"
    sigmoid = "sigmoid"
    silu = "silu"
    smooth_leaky_relu = "smooth_leaky_relu"
    sqrt = "sqrt"
    tanh = "tanh"
    truncated_atanh = "truncated_atanh"
    sin = "sin"
    cos = "cos"
    exp = "exp"
    reciprocal = "reciprocal"


class PoolingType(StrEnum):
    max = "max"
    mean = "mean"


class PhlowerIterationSolverType(StrEnum):
    none = "none"
    simple = "simple"
    bb = "bb"  # barzilai_borwein
    cg = "cg"  # conjugate gradient
    bicgstab = "bicgstab"  # BiCGStab
    broyden = "broyden"
    anderson = "anderson"  # Anderson acceleration
    newton = "newton"  # Jacobian-free Newton-Krylov


class PhlowerCGPreconditionType(StrEnum):
    none = "none"
    random_jacobi = "random_jacobi"


class PhlowerHandlerTrigger(StrEnum):
    iteration_completed = "iteration_completed"
    epoch_completed = "epoch_completed"


class TrainerInitializeType(StrEnum):
    none = "none"
    pretrained = "pretrained"
    restart = "restart"


class ContinueTrainingType(StrEnum):
    none = "none"
    lr_decay = "lr_decay"
    optimizer_switch = "optimizer_switch"
