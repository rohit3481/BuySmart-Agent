
from src.shopping_agent.nodes.validate_deals import (
    check_price_plausibility,
)

tests = [
    (
        "HP Omen RTX 5070 Gaming Laptop",
        5814,
        "Gaming laptop under 60000",
        False,
    ),
    (
        "ASUS TUF F16 RTX 4050",
        4894,
        "New gaming laptop under 5000",
        False,
    ),
    (
        "Acer Nitro Gaming Laptop",
        55000,
        "Gaming laptop under 60000",
        True,
    ),
    (
        "Redmi 15 5G",
        19999,
        "Smartphone under 20000",
        True,
    ),
    (
        "Redmi 10 Prime",
        8570,
        "Smartphone under 15000",
        True,
    ),
    (
        "Refurbished Dell Laptop",
        8000,
        "Refurbished laptop under 10000",
        True,
    ),
    (
        "Refurbished Dell Laptop",
        15000,
        "New laptop under 20000",
        False,
    ),
    (
        "Gaming Laptop EMI per month",
        3500,
        "Gaming laptop under 60000",
        False,
    ),
    (
        "Running Shoes",
        999,
        "Running shoes under 2000",
        True,
    ),
    (
        "Smartphone",
        None,
        "Smartphone under 20000",
        False,
    ),
    (
        "Laptop",
        float("nan"),
        "Laptop under 60000",
        False,
    ),
]

for title, price, query, expected in tests:

    product = {
        "title": title,
        "price": price,
    }

    actual, reason = check_price_plausibility(
        product,
        query,
    )

    assert actual == expected, (
        f"FAILED: {title} | "
        f"Expected={expected} | Actual={actual}"
    )

    print(
        f"PASS | {title} | "
        f"{'Accepted' if actual else 'Rejected'}"
    )

    if reason:
        print(f"       Reason: {reason}")

print(f"\nALL {len(tests)} GUARDRAIL TESTS PASSED")
