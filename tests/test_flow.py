"""Unit tests for single-function data flow extraction (chunking.flow).

Covers the supported languages, the variable filter, limit truncation,
line numbering and unsupported-language handling.
"""

import pytest

from code_intelligence.chunking.flow import function_flows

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
