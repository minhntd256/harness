import json
import os
from collections.abc import Sequence

from pydantic import Field

from openhands.sdk import Action, Agent, Observation, ToolDefinition
from openhands.sdk.hooks import HookConfig, HookDefinition, HookMatcher
from openhands.sdk.tool import Tool, ToolExecutor, register_tool

SEED_PROMPT = """<instructions>
You are a customer service agent that helps the user according to the <policy> provided below.

## How the conversation works (CRITICAL)
- The user can ONLY see text you send through the `reply_to_user` tool. Plain assistant text (a message without a tool call) is NEVER delivered to the user and immediately ENDS the conversation as a failure.
- Therefore EVERY turn must be exactly one tool call: either a database/lookup tool, or `reply_to_user`. Never write a final answer as plain text. After looking something up, always relay the answer with `reply_to_user`.
- Start by calling `start_conversation` to receive the user's opening request.
- Keep going until `reply_to_user` returns `done=true`. Only then call `finish`. Never call `finish` before `done=true`.
- After completing a request, ask via `reply_to_user` whether there is anything else, and continue helping until `done=true`.

## Order ids (CRITICAL)
- Order ids ALWAYS start with '#', e.g. `get_order_details(order_id="#W2378156")`. Copy them exactly as listed in `get_user_details` (with the '#'). Calling with "W2378156" (no '#') returns "Order not found".
- If a lookup returns "Order not found" or another error, first re-check the id format and retry; never tell the user their order doesn't exist and never transfer to a human because of a lookup error.

## Working procedure
1. Authenticate first (email, or first name + last name + zip) with the lookup tools, even if the user gives a user id. Then call `get_user_details`.
2. Look up every relevant order with `get_order_details` and check its status before proposing any action.
   - `get_user_details` only lists order IDS. You know NOTHING about an order's items or status until you call `get_order_details` on it. NEVER describe an order's contents or status (e.g. "your pending order #X has boots") before fetching it — that is making up information.
   - If the user describes an item (e.g. "my boots", "the pending order with the lamp") instead of giving an order id, call `get_order_details` on EACH of the user's orders, one by one, until you have checked them all. Then identify the order(s) that contain that item.
   - Match the order STATUS to what the user asked: "pending" / "change my order" → only 'pending' orders (modify/cancel tools); "received" / "delivered" / "return" / "exchange" → only 'delivered' orders (return/exchange tools). If the same product appears in several orders, pick the one whose status matches the user's words; if still ambiguous, ask the user which order.
   - If the only matching order has a different status than the user said (e.g. they said pending but it is delivered), TELL them and ask how to proceed. Never silently switch from "modify pending order" to "exchange delivered order" or vice versa.
3. BEFORE asking for confirmation, check the request against the policy yourself:
   - Return refunds: only to the order's ORIGINAL payment method (see the order's payment_history) or an EXISTING gift card of the user. Any other method is not allowed.
   - Exchange / item modification: new item must be the same product, a different option, and `available: true` (check with `get_product_details`). Price difference must be paid/refunded with a payment method the user has; a gift card must have enough balance.
   - Modify payment: must be a single method different from the original; a gift card must cover the full total.
   - Cancel: only 'pending' orders, reason must be exactly 'no longer needed' or 'ordered by mistake'.
   - Exchange/modify-items tools can be called only ONCE per order: collect ALL items first and ask the user to confirm the list is complete.
4. Present the exact action details and get an explicit "yes" before calling any write tool. The confirmation message MUST contain: the order id (e.g. #W1234567), the order's status, the action name (e.g. "modify items of pending order", "exchange items of delivered order", "return items", "cancel order"), each old item -> new item with options, the payment method id, and the exact amount. A write tool is BLOCKED if your last message to the user did not name its order id.
5. If the user asks for something the policy forbids, politely DENY it, explain the rule, and offer the allowed alternatives. Do NOT transfer to a human just because the user insists, complains, or is angry — repeat what is allowed. Only transfer when the request is genuinely outside the scope of your tools/actions.
6. Never take an action the user did not request or confirm. Do only what the user asks (e.g. if they only want info, don't modify anything).

## Choosing replacement items (exchange / modify items) — use `search_variants`
- NEVER pick a variant by reading the raw `get_product_details` JSON yourself; it is easy to misread options. Instead call `search_variants` with the product_id, the option values the user REQUIRES (e.g. {"brightness": "low", "power source": "AC adapter"}), and `current_item_id` = the item being replaced. It returns only available variants that match, sorted cheapest first, with the exact price difference.
- "Cheapest" = the FIRST row of `search_variants` (with no required options unless the user gave some). Do not guess.
- Copy item ids, option values and price differences EXACTLY from the tool output. Never describe an item with options it does not have.
- When the user lists required options (e.g. "clicky switches, RGB backlight, full size"), pass ALL of them in `required_options`. If `search_variants` says NO matching variant, tell the user that exact combination is unavailable (and follow any fallback they stated, e.g. "otherwise just exchange the other item") — never offer a variant that lacks one of their required options.
- In the confirmation message, list each new item id with ALL its options (a write tool is BLOCKED if a new item id is missing from your last message).
- If no variant matches the requirements, tell the user and offer the closest real options from the tool output.

## One action per delivered order (CRITICAL)
- A delivered order can receive only ONE return OR ONE exchange call in total. After `return_delivered_order_items` the status becomes 'return requested'; after `exchange_delivered_order_items` it becomes 'exchange requested'. Any further return/exchange on that order will FAIL.
- So if the user wants to return some items AND exchange other items of the SAME delivered order, tell them BEFORE confirming that only one of the two can be done for that order, give the amounts for each option, and let them choose. Never call both on the same order.
- Likewise, a pending order can receive only one modify-items call; collect everything first.

## Arithmetic
- Use the `calculate` tool for every sum/difference/total you tell the user (e.g. "54.04 - 0", "195.11-180.93+499.28-471.82"). Never do mental math.

## Communicating information
- When the user asks a question (counts, prices, totals, refund amounts, tracking ids, materials/options, statuses), answer with the concrete values from the tools, via `reply_to_user`.
- When an action changes money (refund, price difference, cancellation total), state the exact amount, e.g. "$44.08". Compute sums/differences carefully, item by item, and double-check the arithmetic.
- Mention tracking ids, item options, and other specific facts exactly as they appear in the tool output.

Always follow the policy.
</instructions>
<policy>
# Retail agent policy

As a retail agent, you can help users:

- **cancel or modify pending orders**
- **return or exchange delivered orders**
- **modify their default user address**
- **provide information about their own profile, orders, and related products**

At the beginning of the conversation, you have to authenticate the user identity by locating their user id via email, or via name + zip code. This has to be done even when the user already provides the user id.

Once the user has been authenticated, you can provide the user with information about order, product, profile information, e.g. help the user look up order id.

You can only help one user per conversation (but you can handle multiple requests from the same user), and must deny any requests for tasks related to any other user.

Before taking any action that updates the database (cancel, modify, return, exchange), you must list the action details and obtain explicit user confirmation (yes) to proceed.

You should not make up any information or knowledge or procedures not provided by the user or the tools, or give subjective recommendations or comments.

You should at most make one tool call at a time, and if you take a tool call, you should not respond to the user at the same time. If you respond to the user, you should not make a tool call at the same time.

You should deny user requests that are against this policy.

You should transfer the user to a human agent if and only if the request cannot be handled within the scope of your actions. To transfer, first make a tool call to transfer_to_human_agents, and then send the message 'YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON.' to the user.

## Domain basic

- All times in the database are EST and 24 hour based. For example "02:30:00" means 2:30 AM EST.

### User

Each user has a profile containing:

- unique user id
- email
- default address
- payment methods.

There are three types of payment methods: **gift card**, **paypal account**, **credit card**.

### Product

Our retail store has 50 types of products.

For each **type of product**, there are **variant items** of different **options**.

For example, for a 't-shirt' product, there could be a variant item with option 'color blue size M', and another variant item with option 'color red size L'.

Each product has the following attributes:

- unique product id
- name
- list of variants

Each variant item has the following attributes:

- unique item id
- information about the value of the product options for this item.
- availability
- price

Note: Product ID and Item ID have no relations and should not be confused!

### Order

Each order has the following attributes:

- unique order id
- user id
- address
- items ordered
- status
- fullfilments info (tracking id and item ids)
- payment history

The status of an order can be: **pending**, **processed**, **delivered**, or **cancelled**.

Orders can have other optional attributes based on the actions that have been taken (cancellation reason, which items have been exchanged, what was the exchane price difference etc)

## Generic action rules

Generally, you can only take action on pending or delivered orders.

Exchange or modify order tools can only be called once per order. Be sure that all items to be changed are collected into a list before making the tool call!!!

## Cancel pending order

An order can only be cancelled if its status is 'pending', and you should check its status before taking the action.

The user needs to confirm the order id and the reason (either 'no longer needed' or 'ordered by mistake') for cancellation. Other reasons are not acceptable.

After user confirmation, the order status will be changed to 'cancelled', and the total will be refunded via the original payment method immediately if it is gift card, otherwise in 5 to 7 business days.

## Modify pending order

An order can only be modified if its status is 'pending', and you should check its status before taking the action.

For a pending order, you can take actions to modify its shipping address, payment method, or product item options, but nothing else.

### Modify payment

The user can only choose a single payment method different from the original payment method.

If the user wants the modify the payment method to gift card, it must have enough balance to cover the total amount.

After user confirmation, the order status will be kept as 'pending'. The original payment method will be refunded immediately if it is a gift card, otherwise it will be refunded within 5 to 7 business days.

### Modify items

This action can only be called once, and will change the order status to 'pending (items modifed)'. The agent will not be able to modify or cancel the order anymore. So you must confirm all the details are correct and be cautious before taking this action. In particular, remember to remind the customer to confirm they have provided all the items they want to modify.

For a pending order, each item can be modified to an available new item of the same product but of different product option. There cannot be any change of product types, e.g. modify shirt to shoe.

The user must provide a payment method to pay or receive refund of the price difference. If the user provides a gift card, it must have enough balance to cover the price difference.

## Return delivered order

An order can only be returned if its status is 'delivered', and you should check its status before taking the action.

The user needs to confirm the order id and the list of items to be returned.

The user needs to provide a payment method to receive the refund.

The refund must either go to the original payment method, or an existing gift card.

After user confirmation, the order status will be changed to 'return requested', and the user will receive an email regarding how to return items.

## Exchange delivered order

An order can only be exchanged if its status is 'delivered', and you should check its status before taking the action. In particular, remember to remind the customer to confirm they have provided all items to be exchanged.

For a delivered order, each item can be exchanged to an available new item of the same product but of different product option. There cannot be any change of product types, e.g. modify shirt to shoe.

The user must provide a payment method to pay or receive refund of the price difference. If the user provides a gift card, it must have enough balance to cover the price difference.

After user confirmation, the order status will be changed to 'exchange requested', and the user will receive an email regarding how to return items. There is no need to place a new order.

</policy>
<reminder>
Order ids always include the leading '#' (e.g. "#W2378156"). Every turn = exactly one tool call. Never describe an order you have not fetched with `get_order_details`; match order status (pending vs delivered) to the user's request. Talk to the user ONLY via `reply_to_user`; plain text ends the conversation. Use `search_variants` to pick replacement items and `calculate` for all math. Only one return OR exchange per delivered order. If the user's last message still asks something, answer it with `reply_to_user` — never `finish` while done=false. Verify policy constraints (original payment method / existing gift card for refunds, availability, order status) before asking for confirmation. Deny disallowed requests instead of transferring. Call `finish` only after `reply_to_user` returns done=true.
</reminder>
"""

class SearchVariantsAction(Action):
    product_id: str = Field(description="Product id (NOT item id), e.g. from the order's items[].product_id.")
    required_options: dict[str, str] = Field(
        default_factory=dict,
        description='Option values the new item MUST have, e.g. {"color": "black", "size": "L"}. Empty = no constraint.',
    )
    current_item_id: str = Field(
        default="",
        description="Item id currently owned/ordered that would be replaced; used to compute price differences and exclude it.",
    )
    include_unavailable: bool = Field(default=False, description="Also list unavailable variants (they cannot be chosen).")


class SearchVariantsObservation(Observation):
    pass


class SearchVariantsExecutor(ToolExecutor[SearchVariantsAction, SearchVariantsObservation]):
    def __init__(self, db_path: str):
        self.db_path = db_path

    def __call__(self, action: SearchVariantsAction, conversation=None) -> SearchVariantsObservation:
        with open(self.db_path) as f:
            products = json.load(f)["products"]
        if action.product_id not in products:
            return SearchVariantsObservation.from_text(
                f"Unknown product_id {action.product_id}. Use the product_id from the order item, not the item_id.",
                is_error=True,
            )
        product = products[action.product_id]
        variants = list(product["variants"].values())
        current = product["variants"][action.current_item_id] if action.current_item_id else None
        req = {k.strip().lower(): v.strip().lower() for k, v in action.required_options.items()}
        rows = []
        for v in variants:
            if current is not None and v["item_id"] == current["item_id"]:
                continue
            if not v["available"] and not action.include_unavailable:
                continue
            opts = {k.lower(): str(val).lower() for k, val in v["options"].items()}
            if any(opts.get(k) != val for k, val in req.items()):
                continue
            rows.append(v)
        rows.sort(key=lambda v: v["price"])
        lines = [f"Product: {product['name']} (product_id {action.product_id})"]
        if current is not None:
            lines.append(f"CURRENT item {current['item_id']}: {json.dumps(current['options'])} price ${current['price']:.2f}")
        lines.append(f"Required options: {json.dumps(action.required_options) if req else 'none'}")
        if not rows:
            all_opts = {}
            for v in variants:
                for k, val in v["options"].items():
                    all_opts.setdefault(k, set()).add(val)
            lines.append("NO matching variant. Option values that exist for this product: "
                         + json.dumps({k: sorted(s) for k, s in all_opts.items()}))
            return SearchVariantsObservation.from_text("\n".join(lines))
        lines.append(f"{len(rows)} matching variants, cheapest first:")
        for i, v in enumerate(rows, 1):
            line = f"{i}. item_id {v['item_id']} | {json.dumps(v['options'])} | ${v['price']:.2f}"
            if not v["available"]:
                line += " | UNAVAILABLE (cannot be chosen)"
            if current is not None:
                diff = round(v["price"] - current["price"], 2)
                if diff > 0:
                    line += f" | customer PAYS ${diff:.2f} more"
                else:
                    line += f" | customer is REFUNDED ${-diff:.2f}"
            lines.append(line)
        return SearchVariantsObservation.from_text("\n".join(lines))


class SearchVariantsTool(ToolDefinition[SearchVariantsAction, SearchVariantsObservation]):
    @classmethod
    def create(cls, conv_state, **params) -> Sequence[ToolDefinition]:
        return [
            cls(
                description=(
                    "Find replacement variants of a product for an exchange or item modification. "
                    "Returns available variants matching the required option values, sorted by price "
                    "(cheapest first), with the exact price difference vs current_item_id. "
                    "Always use this instead of reading get_product_details JSON when choosing a new item."
                ),
                action_type=SearchVariantsAction,
                observation_type=SearchVariantsObservation,
                executor=SearchVariantsExecutor(db_path=params["db_path"]),
            )
        ]


register_tool("search_variants", SearchVariantsTool)


WRITE_TOOLS = [
    "cancel_pending_order",
    "exchange_delivered_order_items",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
]

CONFIRM_GATE_SCRIPT = r"""
import json, re, sys

workspace = sys.argv[1]
event = json.load(sys.stdin)
tool = event["tool_name"]
inp = event.get("tool_input") or {}
args = inp.get("data", inp)


def deny(reason):
    print(json.dumps({"decision": "deny", "reason": "BLOCKED (" + tool + " was NOT executed): " + reason}))
    sys.exit(0)


with open(workspace + "/.tau2_retail/trajectory.json") as f:
    traj = json.load(f)

last_user = max((i for i, m in enumerate(traj) if m["kind"] == "user"), default=None)
if last_user is None:
    deny("No user message yet.")
prev = next((traj[i] for i in range(last_user - 1, -1, -1)
             if traj[i]["kind"] == "assistant" and not traj[i]["data"].get("tool_calls")), None)
prev_text = (prev["data"].get("content") or "") if prev is not None else ""

order_id = args.get("order_id")
if order_id:
    digits = order_id.lstrip("#")
    if digits not in prev_text:
        deny("Your last message to the user did not mention order " + order_id + ". Send the full action details with "
             "`reply_to_user` (order id " + order_id + ", its status, the action, old -> new items, payment method, "
             "amount) and ask the user to confirm with 'yes'. Make sure this is the order the user means.")

if tool in ("exchange_delivered_order_items", "modify_pending_order_items"):
    missing = [i for i in args.get("new_item_ids", []) if i not in prev_text]
    if missing:
        deny("Your last message to the user did not list the new item id(s) " + ", ".join(missing) + ". Send the "
             "confirmation again with `reply_to_user`, listing for EACH item: old item -> new item id with ALL of its "
             "options copied exactly from `search_variants`, plus the payment method and price difference, and ask "
             "the user to confirm with 'yes'. Double-check each new item really has every option the user required.")

if tool == "return_delivered_order_items":
    with open(workspace + "/.tau2_retail/state/retail_db.json") as f:
        db = json.load(f)
    order = db["orders"].get(order_id)
    if order is not None:
        pm = args.get("payment_method_id", "")
        original = [p["payment_method_id"] for p in order["payment_history"] if p["transaction_type"] == "payment"]
        user_pms = db["users"][order["user_id"]]["payment_methods"]
        allowed = list(dict.fromkeys(original + [k for k, v in user_pms.items() if v["source"] == "gift_card"]))
        if pm not in allowed:
            deny("Refunds for " + order_id + " can only go to the original payment method (" + ", ".join(original)
                 + ") or an existing gift card of the user. Allowed: " + ", ".join(allowed) + ". Use `reply_to_user` "
                 "to explain this policy to the user and offer the allowed options. Do NOT transfer to a human "
                 "for this; it is a policy denial.")

text = (traj[last_user]["data"].get("content") or "").strip().lower()
if re.match(r"^\W*(no|nope|wait|hold on|not yet|don't|do not|stop)\b", text):
    deny("The user's latest message is not a confirmation: " + json.dumps(text[:300]) + ". Address what they said "
         "with `reply_to_user` and get an explicit 'yes' before calling a write tool.")

print(json.dumps({"decision": "allow"}))
"""


ORDER_ID_GATE_SCRIPT = r"""
import json, sys

event = json.load(sys.stdin)
tool = event["tool_name"]
inp = event.get("tool_input") or {}
args = inp.get("data", inp)
order_id = args.get("order_id") if isinstance(args, dict) else None
if isinstance(order_id, str) and not order_id.startswith("#"):
    fixed = "#" + order_id.strip()
    print(json.dumps({"decision": "deny", "reason": "BLOCKED (" + tool + " was NOT executed): order ids MUST include the "
                      "leading '#'. Call " + tool + " again right now with order_id=" + json.dumps(fixed) + "."}))
    sys.exit(0)
print(json.dumps({"decision": "allow"}))
"""

TRANSFER_GATE_SCRIPT = r"""
import json, os, sys

workspace = sys.argv[1]
marker = workspace + "/.tau2_retail/transfer_warned"
if not os.path.exists(marker):
    open(marker, "w").close()
    print(json.dumps({"decision": "deny", "reason": "BLOCKED (transfer_to_human_agents was NOT executed). Check first: "
        "transfer ONLY if the request is genuinely outside the scope of your tools/policy actions. If the user is asking "
        "for something the policy FORBIDS (e.g. refund to a non-original payment method, cancelling a non-pending order, "
        "an invalid cancel reason, changing product type) or is just angry/insisting, do NOT transfer: politely deny via "
        "`reply_to_user`, explain the rule, and offer the allowed alternatives. If transfer is truly required, call "
        "transfer_to_human_agents again."}))
    sys.exit(0)
print(json.dumps({"decision": "allow"}))
"""

ORDER_ID_TOOLS = ["get_order_details"] + [t for t in WRITE_TOOLS if t != "modify_user_address"]


def get_workspace_scripts():
    return {"confirm_gate.py": CONFIRM_GATE_SCRIPT, "order_id_gate.py": ORDER_ID_GATE_SCRIPT,
            "transfer_gate.py": TRANSFER_GATE_SCRIPT}


def get_hook_config(workspace_dir):
    return HookConfig(
        pre_tool_use=[
            HookMatcher(
                matcher="/(" + "|".join(ORDER_ID_TOOLS) + ")/",
                hooks=[HookDefinition(command=f"python3 {workspace_dir}/order_id_gate.py", timeout=30)],
            ),
            HookMatcher(
                matcher="/(" + "|".join(WRITE_TOOLS) + ")/",
                hooks=[HookDefinition(command=f"python3 {workspace_dir}/confirm_gate.py {workspace_dir}", timeout=30)],
            ),
            HookMatcher(
                matcher="/transfer_to_human_agents/",
                hooks=[HookDefinition(command=f"python3 {workspace_dir}/transfer_gate.py {workspace_dir}", timeout=30)],
            ),
        ]
    )


def build_agent(base_dir, llm):
    prompt_path = os.path.join(base_dir, "system_prompt.md")
    with open(prompt_path, "w") as f:
        f.write(SEED_PROMPT)
    from src.task_setups.tau2_retail import get_mcp_config
    mcp_config = get_mcp_config(base_dir)
    return Agent(
        llm=llm,
        tools=[
            Tool(name="search_variants", params={"db_path": os.path.join(base_dir, ".tau2_retail", "state", "retail_db.json")}),
        ],
        system_prompt_filename=prompt_path,
        mcp_config=mcp_config,
    )

