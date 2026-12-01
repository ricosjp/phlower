import pathlib

import pydantic
import pytest
import yaml

from phlower.settings import PhlowerModelSetting
from phlower.settings._module_settings import GraphLaplacianSetting


@pytest.mark.parametrize("nodes", [(None), ([10, 10]), ([-1, 10])])
def test__can_accept_valid_n_nodes(nodes: list[int] | None):
    _ = GraphLaplacianSetting(support_name="support", nodes=nodes)


@pytest.mark.parametrize("nodes", [([5]), ([10, 10, 10])])
def test__raise_error_when_invalid_n_nodes(nodes: list[int]):
    with pytest.raises(pydantic.ValidationError, match="Size of nodes must"):
        _ = GraphLaplacianSetting(support_name="support", nodes=nodes)


@pytest.mark.parametrize("nodes", [([10, 20]), ([3, 6])])
def test__raise_error_when_nodes_are_not_equal(nodes: list[int]):
    with pytest.raises(pydantic.ValidationError, match="Only same nodes"):
        _ = GraphLaplacianSetting(support_name="support", nodes=nodes)


@pytest.mark.parametrize("input_dims, desired", [([10], 10), ([3], 3)])
def test__gather_input_dims(input_dims: list[int], desired: int):
    setting = GraphLaplacianSetting(support_name="support")

    assert setting.gather_input_dims(*input_dims) == desired


@pytest.mark.parametrize("input_dims", [([]), ([10, 3])])
def test__raise_error_when_invalid_input_dims(input_dims: list[int]):
    setting = GraphLaplacianSetting(support_name="support")

    with pytest.raises(ValueError, match="num of input should be 1"):
        setting.gather_input_dims(*input_dims)


@pytest.mark.parametrize(
    "input_dims, desired", [([3], [3, 3]), ([10], [10, 10])]
)
def test__get_default_nodes(input_dims: list[int], desired: list[int]):
    setting = GraphLaplacianSetting(support_name="support")

    assert setting.get_default_nodes(*input_dims) == desired


def test__nodes_is_update_after_overwrite_nodes():
    setting = GraphLaplacianSetting(support_name="support")

    assert setting.get_n_nodes() is None

    setting.overwrite_nodes([3, 3])
    assert setting.get_n_nodes() == [3, 3]


def test__reference_is_not_necessary():
    setting = GraphLaplacianSetting(support_name="support")

    assert not setting.need_reference


# region E2E tests only for GraphLaplacianSetting

_TEST_DATA_DIR = pathlib.Path(__file__).parent / "data/graph_laplacian_setting"


def test__nodes_after_resolve():
    with open(_TEST_DATA_DIR / "check_graph_laplacian_nodes.yml") as fr:
        content = yaml.load(fr, Loader=yaml.SafeLoader)

    setting = PhlowerModelSetting(**content["model"])
    setting.network.resolve(is_first=True)

    assert len(content["misc"]["tests"].items()) > 0

    for key, value in content["misc"]["tests"].items():
        target = setting.network.search_module_setting(key)
        assert target.get_n_nodes() == value


# endregion
