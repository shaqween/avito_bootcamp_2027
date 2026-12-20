import unittest
import pandas as pd
from evaluate import calculate
from candidate import gen

class TestMetrics(unittest.TestCase):
    def test_task_example(self):
        data = pd.DataFrame({"chat_id": ["007", "008", "009", "010", "011"],
                             "vertical": ["Goods"]*5,
                             "target": ["13 тысяч", "NONE", "8.5к", "шесть сотен", "NONE"]})
        pred = pd.DataFrame({"chat_id": data.chat_id,
                             "target_price": ["13 тысяч", "1 лям", "8к", "NONE", "NONE"]})
        result = calculate(pred, data)
        self.assertEqual(result["verticals"]["Goods"], {"P":3, "T":3, "C":1, "F1":1/3})
    def test_candidate_preserves_span(self):
        message = "За 12,5к заберу?"
        self.assertIn("12,5к", [message[a:b] for a, b in gen(message)])
    def test_no_normalization_in_metric(self):
        d = pd.DataFrame({"chat_id": ["007"], "vertical": ["Goods"], "target": ["12,5к"]})
        p = pd.DataFrame({"chat_id": ["007"], "target_price": ["12500"]})
        self.assertEqual(calculate(p, d)["macro_f1"], 0)
if __name__ == "__main__":
    unittest.main()
