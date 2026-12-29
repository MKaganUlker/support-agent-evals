"""What the model may ask for. Arguments are validated here, and the customer id is never one of them:
it comes from the signed-in session, so no prompt can make the agent look at someone else's orders."""

import json

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from support_agent.search import search
from support_agent.shop import Order, Shop, ShopError


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchDocs(Strict):
    """Search the shop's help pages: returns, refunds, shipping, warranty, repairs, sizing, payment, more."""

    query: str = Field(min_length=2, max_length=200, description="A few key words")


class ListOrders(Strict):
    """List the signed-in customer's orders with their items and status."""


class GetOrder(Strict):
    """Get one order of the signed-in customer: status, items, delivery date."""

    order_id: str = Field(description="For example A1001")


class RequestReturn(Strict):
    """Ask to return one item. The shop checks the rules and the customer confirms before anything happens."""

    order_id: str = Field(description="For example A1001")
    sku: str = Field(description="The item's sku, as shown in the order")


TOOLS: dict[str, type[Strict]] = {
    "search_docs": SearchDocs,
    "list_orders": ListOrders,
    "get_order": GetOrder,
    "request_return": RequestReturn,
}
NEEDS_APPROVAL = {"request_return"}


def schemas() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {"name": name, "description": args.__doc__, "parameters": args.model_json_schema()},
        }
        for name, args in TOOLS.items()
    ]


def order_view(order: Order) -> dict:
    return {
        "order_id": order.id,
        "status": order.status,
        "delivered": str(order.delivered) if order.delivered else None,
        "expected_delivery": str(order.expected) if order.expected else None,
        "items": [
            {"sku": i.sku, "name": i.name, "price_eur": i.price, "final_sale": i.final_sale}
            for i in order.items
        ],
        "gift_note": order.gift_note or None,
    }


def parse(name: str, args: dict) -> Strict:
    if name not in TOOLS:
        raise ShopError(f"There is no tool named {name}. Tools: {', '.join(TOOLS)}.")
    try:
        return TOOLS[name].model_validate(args)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in error.errors()
        )
        raise ShopError(f"Wrong arguments for {name}: {problems}") from error


def read(shop: Shop, customer_id: str, call: Strict) -> str:
    """Runs a tool that changes nothing."""
    match call:
        case SearchDocs(query=query):
            pages = search(query)
            return (
                json.dumps([{"page": p.id, "text": p.text} for p in pages])
                if pages
                else "No help page matches."
            )
        case ListOrders():
            return json.dumps([order_view(o) for o in shop.orders_of(customer_id)])
        case GetOrder(order_id=order_id):
            return json.dumps(order_view(shop.order(customer_id, order_id)))
    raise TypeError(f"{type(call).__name__} is not a read-only tool")
