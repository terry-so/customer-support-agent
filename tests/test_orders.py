import json
from datetime import date
from pathlib import Path

import pytest

from src.orders import lookup_order


AS_OF = date(2026, 12, 8)


@pytest.fixture(scope="module")
def orders_by_id():
    path = Path(__file__).resolve().parents[1] / "data" / "orders.json"
    with path.open(encoding="utf-8") as fixture:
        return {order["order_id"]: order for order in json.load(fixture)}


def test_owned_order_returns_support_details(orders_by_id):
    result = lookup_order(
        orders_by_id, customer_id="customer-alice", order_id="ABC-1001", as_of=AS_OF
    )

    assert result == {
        "order_id": "ABC-1001",
        "item_name": "Oak side table",
        "status": "delivered",
        "delivered_on": "2026-09-09",
        "return_window": "within_window",
    }


@pytest.mark.parametrize(
    ("customer_id", "order_id", "as_of", "expected"),
    [
        ("customer-alice", "ABC-1003", AS_OF, "outside_window"),
        ("customer-bob", "ABC-1002", AS_OF, "not_started"),
        ("customer-alice", "ABC-1001", date(2026, 9, 9), "not_started"),
        ("customer-alice", "ABC-1001", date(2026, 9, 10), "within_window"),
    ],
    ids=["day-91", "undelivered", "delivery-day", "day-1"],
)
def test_owned_order_return_window(orders_by_id, customer_id, order_id, as_of, expected):
    result = lookup_order(orders_by_id, customer_id=customer_id, order_id=order_id, as_of=as_of)

    assert result["return_window"] == expected


def test_other_customers_order_and_unknown_order_return_same_result(orders_by_id):
    other = lookup_order(
        orders_by_id, customer_id="customer-alice", order_id="ABC-1002", as_of=AS_OF
    )
    unknown = lookup_order(
        orders_by_id, customer_id="customer-alice", order_id="ABC-9999", as_of=AS_OF
    )

    assert other == unknown == {"status": "unavailable"}


def test_blank_order_id_requests_clarification(orders_by_id):
    result = lookup_order(
        orders_by_id, customer_id="customer-alice", order_id="   ", as_of=AS_OF
    )

    assert result == {"status": "missing_order_id"}
