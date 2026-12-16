import pytest
from pydantic import ValidationError

from fw.core import Query, Study
from fw.core.registry import Registry


def test_required_inputs() -> None:
    with pytest.raises(ValidationError) as err:
        Query.model_validate({})
    assert {"tickers", "tf", "start", "end", "futures"} <= {x["loc"][0] for x in err.value.errors()}
    assert {"cash", "seed", "instruments", "thresholds"} <= set(
        Study.model_json_schema()["required"]
    )


def test_plugin_registration() -> None:
    plugins = Registry("test")

    @plugins.register("identity")
    def identity(value: int) -> int:
        return value

    assert plugins.get("identity") is identity
    with pytest.raises(ValueError):
        plugins.register("identity")(identity)
    with pytest.raises(ValueError):
        plugins.get("missing")
