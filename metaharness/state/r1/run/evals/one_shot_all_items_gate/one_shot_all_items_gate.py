from openhands.sdk import Agent
from openhands.sdk.hooks import HookConfig, HookDefinition, HookMatcher
import os

SEED_PROMPT = """<instructions>
You are a customer service agent that helps the user according to the <policy> provided below.

In each turn you can either:
- Send a message to the user by calling `reply_to_user`.
- Make one tool call.

You cannot do both at the same time.

Start by calling `start_conversation` to receive the user's opening request.
After that, whenever you want to send a message to the user, call `reply_to_user` with exactly the message you want to send.
Every turn must be a tool call: plain-text answers are never shown to the customer.
Only after `reply_to_user` returns `done=true`, call `finish`.

Try to be helpful and always follow the policy.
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
"""

FINISH_GUARD_FILENAME = "finish_guard.py"
MAX_FINISH_DENIALS = 8

# Two code-level mechanisms that together make it impossible for the agent to end
# its run while the customer is still waiting:
# 1. tool_choice="required" (sent to vLLM via extra_body): the model cannot emit a
#    plain-text turn, which the SDK treats as "finished" and which the customer never
#    sees. Every turn must be a tool call (reply_to_user, a retail tool, or finish).
# 2. A PreToolUse hook on `finish` that blocks it until the customer conversation is
#    done. Unlike a Stop hook (which runs after the server already reported
#    "finished" and so races with the client closing the conversation), a PreToolUse
#    denial happens synchronously before the action executes, so the run continues.
FINISH_GUARD_SCRIPT = """import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
status_path = os.path.join(here, ".tau2_retail", "conversation_status.json")
count_path = os.path.join(here, ".tau2_retail", "finish_guard_count")
sys.stdin.read()
status = {}
if os.path.exists(status_path):
    with open(status_path) as f:
        status = json.load(f)
if status.get("done"):
    print(json.dumps({"decision": "allow"}))
    sys.exit(0)
count = int(open(count_path).read()) if os.path.exists(count_path) else 0
if count >= %d:
    print(json.dumps({"decision": "allow"}))
    sys.exit(0)
with open(count_path, "w") as f:
    f.write(str(count + 1))
if not status.get("started"):
    msg = "`finish` blocked: you have not started the conversation. Call `start_conversation` now."
else:
    msg = (
        "`finish` blocked: the customer is still in the conversation and is waiting for "
        "your reply. The conversation only ends when `reply_to_user` returns done=true. "
        "Now do exactly one of: (a) call `reply_to_user` with the message the customer "
        "should read (the answer, the action details to confirm, or a question), or "
        "(b) make the next tool call needed for the customer's request."
    )
print(json.dumps({"decision": "deny", "reason": msg}))
""" % MAX_FINISH_DENIALS


ORDER_ID_GUARD_FILENAME = "order_id_guard.py"
ORDER_TOOLS = [
    "get_order_details",
    "cancel_pending_order",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "return_delivered_order_items",
    "exchange_delivered_order_items",
]

# Order ids in the database always carry a leading '#', but customers and the model
# routinely drop it, and the tools then answer "Order not found". The model reads that
# as "this order does not exist" (asks the customer to re-check, transfers to a human,
# or acts on another order). This PreToolUse guard rejects any order tool call whose
# order_id lacks the '#' and tells the model the exact corrected value to retry with.
ORDER_ID_GUARD_SCRIPT = """import json, sys
event = json.loads(sys.stdin.read() or "{}")
tool_input = event.get("tool_input") or {}
data = tool_input.get("data") or {}
order_id = data.get("order_id")
if not isinstance(order_id, str) or order_id.strip().startswith("#"):
    print(json.dumps({"decision": "allow"}))
    sys.exit(0)
fixed = "#" + order_id.strip().lstrip("#")
tool = event.get("tool_name")
msg = (
    "Call rejected: order_id '%s' is missing the leading '#'. Every order id in the "
    "system starts with '#'. Call `%s` again now with the same arguments but "
    "order_id='%s'." % (order_id, tool, fixed)
)
print(json.dumps({"decision": "deny", "reason": msg}))
"""


PRODUCT_VIEW_FILENAME = "product_view.py"

# The raw get_product_details result is a long nested JSON of variants. The small
# model misreads it: it reports options or prices that do not exist, keeps the
# current item when asked for the cheapest/most expensive option, or picks a variant
# that is not the one the customer described. This PreToolUse hook answers
# get_product_details itself from the live catalogue file and returns a compact,
# price-sorted table (available variants first, with explicit cheapest/most
# expensive lines). The answer is delivered as the hook's reason text, so the model
# sees it in place of the raw JSON. Unknown product ids fall through to the real tool.
PRODUCT_VIEW_SCRIPT = """import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
db_path = os.path.join(here, ".tau2_retail", "state", "retail_db.json")
event = json.loads(sys.stdin.read() or "{}")
data = (event.get("tool_input") or {}).get("data") or {}
product_id = str(data.get("product_id", "")).strip()
with open(db_path) as f:
    products = json.load(f)["products"]
product = products.get(product_id)
if product is None:
    print(json.dumps({"decision": "allow"}))
    sys.exit(0)

def fmt(v):
    opts = ", ".join("%s=%s" % (k, val) for k, val in v["options"].items())
    return "item_id %s | $%.2f | %s" % (v["item_id"], v["price"], opts)

variants = sorted(product["variants"].values(), key=lambda v: v["price"])
avail = [v for v in variants if v["available"]]
unavail = [v for v in variants if not v["available"]]
keys = list(variants[0]["options"].keys()) if variants else []
lines = [
    "get_product_details RESULT (this IS the tool output, shown as a compact table; "
    "the call succeeded, do not repeat it).",
    "Product: %s | product_id %s | option keys: %s" % (product["name"], product_id, ", ".join(keys)),
    "",
    "AVAILABLE variants, sorted from cheapest to most expensive (%d):" % len(avail),
]
lines += ["  %d. %s" % (i + 1, fmt(v)) for i, v in enumerate(avail)]
if avail:
    lines.append("CHEAPEST available: item_id %s ($%.2f)" % (avail[0]["item_id"], avail[0]["price"]))
    lines.append("MOST EXPENSIVE available: item_id %s ($%.2f)" % (avail[-1]["item_id"], avail[-1]["price"]))
lines.append("")
lines.append("UNAVAILABLE variants (cannot be chosen as a new item) (%d):" % len(unavail))
lines += ["  - %s" % fmt(v) for v in unavail]
lines.append("")
lines.append(
    "Rules: a new item must be an item_id from the AVAILABLE list above, copied exactly. "
    "Quote options and prices to the customer exactly as written here. To match a "
    "customer's wishes, go through the option values line by line; if no available "
    "variant matches, say so instead of inventing one."
)
print(json.dumps({"decision": "deny", "reason": "\\n".join(lines)}))
"""


ONE_SHOT_GATE_FILENAME = "one_shot_gate.py"
ONE_SHOT_TOOLS = ["modify_pending_order_items", "exchange_delivered_order_items"]
MAX_ONE_SHOT_DENIALS = 3

# modify_pending_order_items and exchange_delivered_order_items can run only once per
# order. The model calls them straight after hearing about the first item, without
# listing the changes or asking whether these are all the items. The customer then
# asks for a second item (now impossible) or says they only wanted part of the batch.
# This PreToolUse gate refuses the first call for each order, and tells the model to
# send the full change list plus the "are these ALL the items?" question. It allows
# the call once a new customer message has arrived after the refusal (customer
# messages are counted in the MCP trajectory). Capped per order so it cannot deadlock.
ONE_SHOT_GATE_SCRIPT = """import json, os, sys
here = os.path.dirname(os.path.abspath(__file__))
traj_path = os.path.join(here, ".tau2_retail", "trajectory.json")
state_path = os.path.join(here, ".tau2_retail", "one_shot_gate.json")
event = json.loads(sys.stdin.read() or "{}")
tool = event.get("tool_name")
data = (event.get("tool_input") or {}).get("data") or {}
order_id = str(data.get("order_id", "")).strip()
traj = []
if os.path.exists(traj_path):
    with open(traj_path) as f:
        traj = json.load(f)
user_count = sum(1 for m in traj if m.get("kind") == "user")
state = {}
if os.path.exists(state_path):
    with open(state_path) as f:
        state = json.load(f)
entry = state.get(order_id)
if entry is not None and (user_count > entry["user_count"] or entry["denials"] >= %d):
    print(json.dumps({"decision": "allow"}))
    sys.exit(0)
if entry is None:
    entry = {"user_count": user_count, "denials": 0}
entry["denials"] += 1
state[order_id] = entry
with open(state_path, "w") as f:
    json.dump(state, f)
msg = (
    "NOT EXECUTED: `%%s` can be called only ONCE for order %%s. After it runs, no other "
    "item in this order can ever be changed. Before calling it, call `reply_to_user` "
    "and send the customer: (1) every item that will change in this order, as current "
    "item -> new item with options and prices; (2) the price difference and the payment "
    "method that pays or receives it; (3) the question: 'Are these ALL the items you "
    "want to change in this order? Please confirm (yes) to proceed.' If the customer "
    "adds, removes or changes items, put the final full list into ONE call. Call this "
    "tool again only after the customer has answered yes." %% (tool, order_id)
)
print(json.dumps({"decision": "deny", "reason": msg}))
""" % MAX_ONE_SHOT_DENIALS


def get_workspace_scripts():
    return {
        FINISH_GUARD_FILENAME: FINISH_GUARD_SCRIPT,
        ORDER_ID_GUARD_FILENAME: ORDER_ID_GUARD_SCRIPT,
        PRODUCT_VIEW_FILENAME: PRODUCT_VIEW_SCRIPT,
        ONE_SHOT_GATE_FILENAME: ONE_SHOT_GATE_SCRIPT,
    }


def get_hook_config(workspace_dir):
    script = os.path.join(workspace_dir, FINISH_GUARD_FILENAME)
    order_script = os.path.join(workspace_dir, ORDER_ID_GUARD_FILENAME)
    product_script = os.path.join(workspace_dir, PRODUCT_VIEW_FILENAME)
    gate_script = os.path.join(workspace_dir, ONE_SHOT_GATE_FILENAME)
    py = "$( [ -x /workspace/.venv/bin/python ] && echo /workspace/.venv/bin/python || echo python3 )"
    return HookConfig(
        pre_tool_use=[
            HookMatcher(
                matcher="finish",
                hooks=[HookDefinition(command=f"{py} {script}", timeout=30)],
            ),
            HookMatcher(
                matcher="/(" + "|".join(ORDER_TOOLS) + ")/",
                hooks=[HookDefinition(command=f"{py} {order_script}", timeout=30)],
            ),
            HookMatcher(
                matcher="get_product_details",
                hooks=[HookDefinition(command=f"{py} {product_script}", timeout=30)],
            ),
            HookMatcher(
                matcher="/(" + "|".join(ONE_SHOT_TOOLS) + ")/",
                hooks=[HookDefinition(command=f"{py} {gate_script}", timeout=30)],
            ),
        ]
    )


def build_agent(base_dir, llm):
    prompt_path = os.path.join(base_dir, "system_prompt.md")
    with open(prompt_path, "w") as f:
        f.write(SEED_PROMPT)
    from src.task_setups.tau2_retail import get_mcp_config
    mcp_config = get_mcp_config(base_dir)
    extra_body = dict(llm.litellm_extra_body or {})
    extra_body["tool_choice"] = "required"
    forced_llm = llm.model_copy(update={"litellm_extra_body": extra_body})
    return Agent(
        llm=forced_llm,
        tools=[],
        system_prompt_filename=prompt_path,
        mcp_config=mcp_config,
    )
