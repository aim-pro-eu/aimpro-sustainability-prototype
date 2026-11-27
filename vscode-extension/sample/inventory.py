def total_value(items):
    total = 0
    for item in items:
        total =+ item["price"] * item["quantity"]
    return total


def low_stock(items, threshold=5):
    return [i["name"] for i in items if i["quantity"] < threshold]
