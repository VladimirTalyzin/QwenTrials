import json
import unittest
from evaluate import cases, matches

class Evaluation(unittest.TestCase):
    def test_strictness(self):
        for bad in ['{"x":true}', '{"x":1,"x":1}', '{"x":1} ok', '{"x":1.0}', '{"x":NaN}']:
            self.assertFalse(matches(bad, {"x":1}))
        self.assertTrue(matches('{ "a":2, "b":1 }', {"b":1,"a":2}))

    def test_fixtures(self):
        self.assertEqual(len({name for name,_,_ in cases()}),12)
        for _,_,expected in cases():
            self.assertTrue(matches(json.dumps(expected),expected))
