"""moeatlas.expert_events: the routing events of the chat stream (docs/chat-expert-events.md)."""

import json
import unittest

from moeatlas import expert_events as xe


def meta(**kw):
    m = {"format": xe.FORMAT, "n_experts": 8, "top_k": 2, "layers": [1, 2, 5], "weights": True,
         "source": "fake-runner/1"}
    m.update(kw)
    return m


def route(i, phase="gen", t=None, e=None, w=None):
    r = {"i": i, "phase": phase, "e": e if e is not None else [[0, 1], [2, 3], [7, 6]]}
    if t is not None:
        r["t"] = t
    if w is not None:
        r["w"] = w
    return r


class MetaTests(unittest.TestCase):
    def test_normalized(self):
        m = xe.check_meta(meta(removed={"2": [5, 4]}, extra="dropped"))
        self.assertEqual(m, {"format": xe.FORMAT, "n_experts": 8, "top_k": 2, "layers": [1, 2, 5],
                             "weights": True, "removed": {"2": [4, 5]}, "source": "fake-runner/1"})

    def test_defaults(self):
        m = xe.check_meta({"n_experts": 4, "top_k": 1, "layers": [0]})
        self.assertFalse(m["weights"])
        self.assertEqual(m["removed"], {})
        self.assertIsNone(m["source"])

    def test_refused(self):
        bad = [meta(format="other/1"), meta(n_experts=0), meta(n_experts=True), meta(n_experts=2000),
               meta(top_k=9), meta(top_k=0), meta(layers=[]), meta(layers=[2, 1]), meta(layers=[1, 1]),
               meta(layers=[1.0]), meta(layers=[5000]), meta(weights="yes"),
               meta(removed={"3": [1]}), meta(removed={"1": [8]}), meta(removed={"1": [1, 1]}),
               meta(removed={"1": list(range(8))}), meta(removed={"x": [1]}), meta(removed=[1]),
               meta(source="x" * 101), meta(source=5), "meta", None]
        for b in bad:
            with self.subTest(b=b), self.assertRaises(xe.RouteError):
                xe.check_meta(b)


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.m = xe.check_meta(meta())

    def test_normalized(self):
        r = xe.check_route(route(3, t=" hi", w=[[0.123456, 0.5], [1, 0], [0.25, 0.25]]) | {"x": 1}, self.m)
        self.assertEqual(r, {"i": 3, "phase": "gen", "t": " hi", "e": [[0, 1], [2, 3], [7, 6]],
                             "w": [[0.1235, 0.5], [1.0, 0.0], [0.25, 0.25]]})

    def test_fewer_than_top_k_allowed(self):
        r = xe.check_route(route(0, e=[[0], [2, 3], [7]]), self.m)
        self.assertEqual(r["e"], [[0], [2, 3], [7]])

    def test_weights_ignored_when_meta_says_none(self):
        m = xe.check_meta(meta(weights=False))
        r = xe.check_route(route(0, w=[[1, 1], [1, 1], [1, 1]]), m)
        self.assertNotIn("w", r)

    def test_refused(self):
        bad = [route(-1), route(True), route(0, phase="x"), route(0, e=[[0, 1], [2, 3]]),
               route(0, e=[[0, 1], [2, 3], []]), route(0, e=[[0, 1, 2], [2, 3], [4, 5]]),
               route(0, e=[[0, 8], [2, 3], [4, 5]]), route(0, e=[[0, 0], [2, 3], [4, 5]]),
               route(0, e=[[0, 1.0], [2, 3], [4, 5]]), route(0, t="x" * 65), route(0, t=3),
               route(0, w=[[0.1, 0.2], [0.1, 0.2]]), route(0, w=[[0.1], [0.1, 0.2], [0.1, 0.2]]),
               route(0, w=[[float("nan"), 0.2], [0.1, 0.2], [0.1, 0.2]]),
               route(0, w=[[-0.1, 0.2], [0.1, 0.2], [0.1, 0.2]]),
               route(0, w=[["0.1", 0.2], [0.1, 0.2], [0.1, 0.2]]), [1], None]
        for b in bad:
            with self.subTest(b=b), self.assertRaises(xe.RouteError):
                xe.check_route(b, self.m)

    def test_sum(self):
        s = xe.check_sum({"phase": "prompt", "tokens": 10, "c": [[[0, 10], [3, 2]], [], [[7, 1]]]}, self.m)
        self.assertEqual(s, {"phase": "prompt", "tokens": 10, "c": [[[0, 10], [3, 2]], [], [[7, 1]]]})
        bad = [{"phase": "prompt", "tokens": 0, "c": [[], [], []]},
               {"phase": "prompt", "tokens": 5, "c": [[], []]},
               {"phase": "prompt", "tokens": 5, "c": [[[0, 6]], [], []]},
               {"phase": "prompt", "tokens": 5, "c": [[[0, 0]], [], []]},
               {"phase": "prompt", "tokens": 5, "c": [[[9, 1]], [], []]},
               {"phase": "prompt", "tokens": 5, "c": [[[1, 1], [1, 2]], [], []]},
               {"phase": "prompt", "tokens": 5, "c": [[[1, 1, 1]], [], []]},
               {"phase": "both", "tokens": 5, "c": [[], [], []]}]
        for b in bad:
            with self.subTest(b=b), self.assertRaises(xe.RouteError):
                xe.check_sum(b, self.m)


class FilterTests(unittest.TestCase):
    def test_no_routing_gives_no_summary(self):
        f = xe.RouteFilter()
        self.assertIsNone(f.summary())
        self.assertFalse(f.reported)

    def test_stream(self):
        f = xe.RouteFilter()
        out = f.feed({"experts_meta": meta()})
        self.assertEqual(list(out[0]), ["experts_meta"])
        out += f.feed({"route_sum": {"phase": "prompt", "tokens": 4, "c": [[[0, 4]], [[1, 2]], []]}})
        out += f.feed({"route": [route(0, t="a"), route(1, t="b")]})
        out += f.feed({"route": route(2)})
        kinds = [list(ev)[0] for ev in out]
        self.assertEqual(kinds, ["experts_meta", "route_sum", "route", "route", "route"])
        self.assertEqual(f.summary(), {"tokens": 3, "prompt_tokens": 4, "dropped": 0, "source": "fake-runner/1"})
        for ev in out:                       # every forwarded event is plain JSON
            json.dumps(ev, allow_nan=False)

    def test_routes_before_meta_are_dropped_with_one_note(self):
        f = xe.RouteFilter()
        out = f.feed({"route": route(0)}) + f.feed({"route": route(1)})
        self.assertEqual(out, [{"route_note": xe.NOTE_BAD}])
        self.assertEqual(f.summary(), {"tokens": 0, "prompt_tokens": 0, "dropped": 2, "source": None})

    def test_bad_and_out_of_order_routes(self):
        f = xe.RouteFilter()
        f.feed({"experts_meta": meta()})
        out = f.feed({"route": [route(0), route(0), route(5, e=[[9, 1], [2, 3], [4, 5]]), route(1)]})
        self.assertEqual([list(ev)[0] for ev in out], ["route", "route_note", "route"])
        self.assertEqual(f.summary()["dropped"], 2)
        out = f.feed({"route": {"i": 2}})         # a second malformed one: no second note
        self.assertEqual(out, [])
        self.assertEqual(f.summary()["dropped"], 3)

    def test_prompt_routes_do_not_need_increasing_i(self):
        f = xe.RouteFilter()
        f.feed({"experts_meta": meta()})
        out = f.feed({"route": [route(3, "prompt"), route(1, "prompt"), route(0)]})
        self.assertEqual(len(out), 3)
        self.assertEqual(f.summary()["prompt_tokens"], 2)

    def test_limits(self):
        f = xe.RouteFilter(max_routes=2, max_sums=1)
        f.feed({"experts_meta": meta()})
        out = f.feed({"route": [route(0), route(1), route(2)]})
        self.assertEqual([list(ev)[0] for ev in out], ["route", "route", "route_note"])
        self.assertEqual(out[-1]["route_note"], xe.NOTE_LIMIT)
        s = {"phase": "prompt", "tokens": 1, "c": [[], [], []]}
        self.assertEqual(len(f.feed({"route_sum": s})), 1)
        self.assertEqual(f.feed({"route_sum": s}), [])
        too_many = [route(i) for i in range(10, 10 + xe.MAX_PER_CHUNK + 1)]
        self.assertEqual(f.feed({"route": too_many}), [{"route_note": xe.NOTE_BAD}])

    def test_meta_change_stops_identical_repeat_is_fine(self):
        f = xe.RouteFilter()
        f.feed({"experts_meta": meta()})
        self.assertEqual(f.feed({"experts_meta": meta()}), [])
        out = f.feed({"experts_meta": meta(top_k=1)})
        self.assertEqual(out, [{"route_note": xe.NOTE_META}])
        self.assertEqual(f.feed({"route": route(0)}), [])
        self.assertEqual(f.summary()["dropped"], 2)

    def test_non_object_extension(self):
        f = xe.RouteFilter()
        self.assertEqual(f.feed([1, 2]), [{"route_note": xe.NOTE_BAD}])


if __name__ == "__main__":
    unittest.main()
