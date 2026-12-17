from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, get_ident

from code_intelligence.parsing import get_language_parser


def test_each_worker_owns_its_tree_sitter_parser():
    workers = 4
    barrier = Barrier(workers)

    def get_parser():
        barrier.wait(timeout=5)
        parser = get_language_parser("python")
        tree = parser.parse(b"def example():\n    return 42\n")
        assert tree.root_node.type == "module"
        return get_ident(), id(parser)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(lambda _index: get_parser(), range(workers)))

    assert len({thread_id for thread_id, _parser_id in results}) == workers
    assert len({parser_id for _thread_id, parser_id in results}) == workers
