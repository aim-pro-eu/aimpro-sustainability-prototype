import unittest

def total_value(items):
    return sum(item["price"] * item["quantity"] for item in items)


def low_stock(items, threshold=5):
    return [i["name"] for i in items if i["quantity"] < threshold]

class TestInventory(unittest.TestCase):

    def test_total_value_empty_list(self):
        self.assertEqual(total_value([]), 0)

    def test_total_value_single_item(self):
        items = [{"price": 10, "quantity": 5}]
        self.assertEqual(total_value(items), 50)

    def test_total_value_multiple_items(self):
        items = [
            {"price": 10, "quantity": 5},
            {"price": 20, "quantity": 3},
        ]
        self.assertEqual(total_value(items), 130)

    def test_total_value_zero_quantity(self):
        items = [{"price": 10, "quantity": 0}]
        self.assertEqual(total_value(items), 0)

    def test_total_value_negative_price_quantity(self):
        items = [{"price": -10, "quantity": 5}]
        self.assertEqual(total_value(items), -50)

    def test_low_stock(self):
        items = [
            {"name": "apple", "price": 1, "quantity": 3},
            {"name": "banana", "price": 2, "quantity": 7},
            {"name": "orange", "price": 3, "quantity": 2},
        ]
        self.assertEqual(low_stock(items), ["banana"])

    def test_low_stock_empty(self):
        items = [
            {"name": "apple", "price": 1, "quantity": 10},
            {"name": "banana", "price": 2, "quantity": 10},
        ]
        self.assertEqual(low_stock(items), [])

    def test_total_value_complex(self):
        items = [
            {"price": 10, "quantity": 2},
            {"price": 20, "quantity": 5},
            {"price": 30, "quantity": 1},
            {"price": 40, "quantity": 0}
        ]
        self.assertEqual(total_value(items), 160)

    def test_total_value_negative_items(self):
        items = [
            {"price": -5, "quantity": 2},
            {"price": 10, "quantity": -3}
        ]
        self.assertEqual(total_value(items), -30)
