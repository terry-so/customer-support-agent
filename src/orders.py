from datetime import date


def within_return_window(delivered_on: str | None, *, as_of: date) -> str:
    """Return the timing status under the voluntary return policy (§06.1)."""
    if delivered_on is None:
        return "not_started"

    days_since_delivery = (as_of - date.fromisoformat(delivered_on)).days
    if days_since_delivery < 1:
        return "not_started"
    if days_since_delivery <= 90:
        return "within_window"
    return "outside_window"


def lookup_order(orders_by_id, *, customer_id, order_id, as_of: date):
    """Return support details for an order owned by the current customer."""
    order_id = order_id.strip()
    if not order_id:
        return {"status": "missing_order_id"}

    order = orders_by_id.get(order_id)
    if order is None or order["customer_id"] != customer_id:
        return {"status": "unavailable"}

    return {
        "order_id": order["order_id"],
        "item_name": order["item_name"],
        "status": order["status"],
        "delivered_on": order["delivered_on"],
        "return_window": within_return_window(order["delivered_on"], as_of=as_of),
    }
