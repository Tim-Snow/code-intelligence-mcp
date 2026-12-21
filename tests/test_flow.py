"""Unit tests for single-function data flow extraction (chunking.flow).

Covers the supported languages, the variable filter, limit truncation,
line numbering and unsupported-language handling.
"""

import pytest

from code_intelligence.chunking.flow import function_flows, function_parameters

PYTHON = """\
def add(a, b, offset=0):
    total = a + b + offset
    return total
"""

TYPESCRIPT = """\
function greet(name: string, times = 1): string {
  let msg = "hi " + name;
  return msg;
}
"""

RUST = """\
fn combine(x: i32, y: i32) -> i32 {
    let sum = x + y;
    sum * 2
}
"""

GO = """\
func sum(vals []int, base int) int {
    total := base
    for _, v := range vals {
        total += v
    }
    return total
}
"""

JAVA = """\
class Main {
    int triple(int value) {
        int result = value * 3;
        return result;
    }
}
"""

KOTLIN = """\
fun shift(amount: Int, base: Int): Int {
    val result = base + amount
    return result
}
"""


def _pairs(flows):
    return {(f["src"], f["dst_kind"]) for f in flows}


def test_python_param_and_assign_flows():
    flows, truncated = function_flows("python", PYTHON)
    assert truncated is False
    assert _pairs(flows) == {
        ("a", "use"),
        ("b", "use"),
        ("offset", "use"),
        ("total", "return"),
    }
    total_edge = next(f for f in flows if f["src"] == "total")
    assert total_edge["src_kind"] == "assign"
    a_edge = next(f for f in flows if f["src"] == "a")
    assert a_edge["src_kind"] == "param"
    assert a_edge["line"] == 2


def test_python_variable_filter():
    flows, truncated = function_flows("python", PYTHON, variable="a")
    assert truncated is False
    assert len(flows) == 1
    assert flows[0]["src"] == "a"
    assert flows[0]["dst_kind"] == "use"


def test_python_unknown_variable_returns_empty():
    flows, truncated = function_flows("python", PYTHON, variable="nope")
    assert flows == []
    assert truncated is False


def test_python_limit_truncation():
    flows, truncated = function_flows("python", PYTHON, limit=2)
    assert truncated is True
    assert len(flows) == 2


def test_typescript_flows():
    flows, truncated = function_flows("typescript", TYPESCRIPT)
    assert truncated is False
    pairs = _pairs(flows)
    assert ("name", "use") in pairs
    assert ("msg", "return") in pairs


def test_rust_flows():
    flows, truncated = function_flows("rust", RUST)
    assert truncated is False
    pairs = _pairs(flows)
    assert ("x", "use") in pairs
    assert ("y", "use") in pairs
    assert ("sum", "use") in pairs


def test_rust_limit_truncation():
    flows, truncated = function_flows("rust", RUST, limit=1)
    assert truncated is True
    assert len(flows) == 1


def test_go_flows():
    flows, truncated = function_flows("go", GO)
    assert truncated is False
    pairs = _pairs(flows)
    assert ("vals", "use") in pairs
    assert ("base", "use") in pairs
    assert ("total", "return") in pairs


def test_java_flows():
    flows, truncated = function_flows("java", JAVA)
    assert truncated is False
    pairs = _pairs(flows)
    assert ("value", "use") in pairs
    assert ("result", "return") in pairs


def test_kotlin_flows():
    flows, truncated = function_flows("kotlin", KOTLIN)
    assert truncated is False
    pairs = _pairs(flows)
    assert ("amount", "use") in pairs
    assert ("base", "use") in pairs
    assert ("result", "return") in pairs


def test_unsupported_language_raises():
    with pytest.raises(KeyError):
        function_flows("c", "int main() { return 0; }")


PYTHON_CALL = """\
def apply(value, scale):
    result = process(value, scale, extra=scale)
    return result
"""


def test_call_argument_binding():
    flows, truncated = function_flows("python", PYTHON_CALL)
    assert truncated is False
    value_call = next(
        flow
        for flow in flows
        if flow["src"] == "value" and flow["dst_kind"] == "call-argument"
    )
    assert value_call["argument_position"] == 0
    assert value_call["keyword"] is None
    positional = next(
        flow
        for flow in flows
        if flow["src"] == "scale"
        and flow["dst_kind"] == "call-argument"
        and flow["argument_position"] == 1
    )
    assert positional["keyword"] is None
    keyword = next(
        flow
        for flow in flows
        if flow["src"] == "scale"
        and flow["dst_kind"] == "call-argument"
        and flow["keyword"] == "extra"
    )
    assert keyword["argument_position"] is None
    result_edge = next(flow for flow in flows if flow["src"] == "result")
    assert result_edge["argument_position"] is None
    assert result_edge["keyword"] is None


def test_keyword_label_is_not_a_value_occurrence():
    # ``extra=scale``: the label names the callee's parameter. When the label
    # matches the traced variable name (``max_workers=max_workers``), the
    # label must not produce a second call-site row.
    source = "def apply(scale):\n    result = process(extra=scale)\n    return result\n"
    flows, truncated = function_flows("python", source, "scale")
    assert truncated is False
    call_rows = [
        flow
        for flow in flows
        if flow["src"] == "scale" and flow["dst_kind"] == "call-argument"
    ]
    assert len(call_rows) == 1
    assert call_rows[0]["keyword"] == "extra"
    assert call_rows[0]["argument_position"] is None


def test_composite_expression_argument_maps_by_position():
    source = "def run(a, b):\n    return process(a + b)\n"
    flows, truncated = function_flows("python", source)
    assert truncated is False
    assert {(flow["src"], flow["dst_kind"]) for flow in flows} == {
        ("a", "call-argument"),
        ("b", "call-argument"),
    }
    for flow in flows:
        assert flow["argument_position"] == 0
        assert flow["keyword"] is None


def test_composite_argument_reports_operator():
    source = "def run(a, b):\n    return process(a + b, extra=a)\n"
    flows, truncated = function_flows("python", source, "a")
    assert truncated is False
    composite = next(
        flow for flow in flows if flow["keyword"] is None
    )
    assert composite["composite_operator"] == "+"
    direct = next(flow for flow in flows if flow["keyword"] == "extra")
    assert direct["composite_operator"] is None


def test_composite_labeled_argument_maps_by_keyword():
    source = "def run(a):\n    return process(extra=a * 2)\n"
    flows, truncated = function_flows("python", source, "a")
    assert truncated is False
    assert len(flows) == 1
    assert flows[0]["keyword"] == "extra"
    assert flows[0]["argument_position"] is None


def test_nested_scope_shadow_is_skipped():
    # The nested function's own parameter ``total`` shadows the outer local.
    source = (
        "def outer(total):\n"
        "    def inner(total):\n"
        "        return total\n"
        "    return inner(total)\n"
    )
    flows, truncated = function_flows("python", source, "total")
    assert truncated is False
    lines = sorted(flow["line"] for flow in flows)
    # Only the outer call argument on line 4; the nested body's parameter
    # definition and read (lines 2-3) are shadowed.
    assert lines == [4]


def test_nested_scope_closure_read_is_captured():
    # ``total`` is not defined inside the nested function, so the read is a
    # closure use of the outer variable.
    source = (
        "def outer(total):\n"
        "    def inner(extra):\n"
        "        return total + extra\n"
        "    return inner(1)\n"
    )
    flows, truncated = function_flows("python", source, "total")
    assert truncated is False
    # The nested body reads ``total`` without defining it: the occurrence
    # inside ``inner`` is captured as a return edge of the outer variable.
    assert {(flow["src"], flow["dst_kind"]) for flow in flows} == {
        ("total", "return"),
    }


def test_alias_chain_is_followed_for_traced_variable():
    source = (
        "def run(a):\n"
        "    b = a\n"
        "    c = b\n"
        "    return c + 1\n"
    )
    flows, truncated = function_flows("python", source, "a")
    assert truncated is False
    assert {(flow["src"], flow["src_kind"], flow["dst_kind"], flow["alias"])
            for flow in flows} == {
        ("a", "param", "use", None),    # the ``b = a`` copy line
        ("a", "alias", "use", "b"),     # ``c = b`` reads the copy
        ("a", "alias", "return", "c"),  # the return reads the second copy
    }


def test_alias_following_does_not_change_full_listing():
    source = (
        "def run(a):\n"
        "    b = a\n"
        "    return b\n"
    )
    flows, truncated = function_flows("python", source)
    assert truncated is False
    assert {(flow["src"], flow["dst_kind"], flow["alias"]) for flow in flows} == {
        ("a", "use", None),
        ("b", "return", None),
    }


def test_dynamic_scope_variable_is_traced_when_requested():
    source = "def run():\n    return SETTINGS + 1\n"
    flows, truncated = function_flows("python", source, "SETTINGS")
    assert truncated is False
    assert [(flow["src"], flow["src_kind"], flow["dst_kind"])
            for flow in flows] == [("SETTINGS", "dynamic", "return")]
    # Without a variable filter, undefined names are still ignored.
    flows, _ = function_flows("python", source)
    assert flows == []


def test_function_parameters_supported_languages():
    assert function_parameters("python", PYTHON) == ["a", "b", "offset"]
    assert function_parameters("typescript", TYPESCRIPT) == ["name", "times"]
    assert function_parameters("rust", RUST) == ["x", "y"]
    assert function_parameters("go", GO) == ["vals", "base"]
    assert function_parameters("java", JAVA) == ["value"]
    assert function_parameters("kotlin", KOTLIN) == ["amount", "base"]
    with pytest.raises(KeyError):
        function_parameters("c", "int main() { return 0; }")
